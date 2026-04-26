import argparse
import asyncio
import csv
import json
import os
import re
from datetime import datetime
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel, Field


load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TREND_CSV = ROOT_DIR / "trendgenration" / "trend_cycles_2026.csv"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "query"
DEFAULT_MODEL = os.getenv("OPENAI_QUERY_MODEL", "gpt-5.4-nano")
DEFAULT_CONCURRENCY = int(os.getenv("OPENAI_QUERY_CONCURRENCY", "5"))
FIXED_QUERY_COUNT = 10


def log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


class SearchQuery(BaseModel):
    query: str = Field(..., description="Search query string for the fashion item.")
    gender: str = Field(..., description="Target gender: male or female.")


class SearchQueryList(BaseModel):
    queries: list[SearchQuery]


@dataclass(frozen=True)
class TrendCycle:
    trend: str
    start_date: str
    peak_date: str
    end_date: str
    peak_height: float
    trend_type: str
    cycle_length: int


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug or "trend"


def read_trend_cycles(csv_path: Path) -> list[TrendCycle]:
    with csv_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        return [
            TrendCycle(
                trend=row["Trend"].strip(),
                start_date=row["Trend_Start_Date"].strip(),
                peak_date=row["Trend_Peak_Date"].strip(),
                end_date=row["Trend_End_Date"].strip(),
                peak_height=float(row["Trend_Peak_Hight"]),
                trend_type=row["Type"].strip(),
                cycle_length=int(row["Trend_Cycle_Length"]),
            )
            for row in reader
        ]


def has_completed_output(output_path: Path) -> bool:
    if not output_path.exists() or output_path.stat().st_size == 0:
        return False

    try:
        with output_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
    except json.JSONDecodeError:
        return False

    return bool(payload.get("trend")) and payload.get("query_count", 0) > 0


def incomplete_output_reason(output_path: Path) -> str:
    if not output_path.exists():
        return "file does not exist"
    if output_path.stat().st_size == 0:
        return "file is empty"

    try:
        with output_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
    except json.JSONDecodeError:
        return "file is not valid JSON"

    if not payload.get("trend"):
        return "trend metadata is missing"
    if payload.get("query_count", 0) <= 0:
        return "query_count is missing or zero"
    return "file is complete"


def query_generation_prompt(trend: str) -> str:
    return f"""
<SYSTEM_PROMPT>
  <ROLE>
    You are a fashion search query generator.
  </ROLE>

  <TASK>
    Given one fashion item or trend as input, generate exactly {FIXED_QUERY_COUNT} similar shopping/search queries.
    For each query, also assign the most suitable gender.
  </TASK>

  <INPUT>
    Fashion trend: "{trend}"
  </INPUT>

  <OUTPUT_RULES>
    <RULE>Generate exactly {FIXED_QUERY_COUNT} queries. No more, no less.</RULE>
    <RULE>Each query must have: query (string) and gender (string).</RULE>
    <RULE>Queries should be similar to the input, not unrelated.</RULE>
    <RULE>Use natural fashion search language.</RULE>
    <RULE>Gender must be either: "male" or "female".</RULE>
    <RULE>Queries should be practical for e-commerce search.</RULE>
  </OUTPUT_RULES>

  <QUERY_GENERATION_GUIDELINES>
    <GUIDELINE>Create variations using synonyms, styles, occasions, fits, colors, and garment types.</GUIDELINE>
    <GUIDELINE>Preserve the core fashion idea from the input.</GUIDELINE>
    <GUIDELINE>Assign gender based on typical fashion usage.</GUIDELINE>
    <GUIDELINE>If the item is generally unisex, distribute queries across both genders.</GUIDELINE>
    <GUIDELINE>Include variations for different age groups and styles when relevant.</GUIDELINE>
    <GUIDELINE>Mix specific and general queries for better coverage.</GUIDELINE>
  </QUERY_GENERATION_GUIDELINES>

  <STYLE_GUIDE>
    <TONE>Natural, search-optimized, fashion-aware.</TONE>
    <LANGUAGE>Simple English with common fashion and shopping vocabulary.</LANGUAGE>
  </STYLE_GUIDE>
</SYSTEM_PROMPT>
""".strip()


def parsed_response_content(response: object) -> BaseModel:
    output_parsed = getattr(response, "output_parsed", None)
    if output_parsed is not None:
        return output_parsed

    for output in getattr(response, "output", []):
        for item in getattr(output, "content", []):
            refusal = getattr(item, "refusal", None)
            if refusal:
                raise RuntimeError(f"OpenAI refused the request: {refusal}")
            parsed = getattr(item, "parsed", None)
            if parsed is not None:
                return parsed

    raise RuntimeError("OpenAI response did not include parsed structured output.")


async def parse_with_openai(
    client: AsyncOpenAI,
    *,
    model: str,
    prompt: str,
    text_format: type[BaseModel],
    max_output_tokens: int,
) -> BaseModel:
    response = await client.responses.parse(
        model=model,
        input=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        text_format=text_format,
        max_output_tokens=max_output_tokens,
    )
    return parsed_response_content(response)


async def generate_queries_for_trend(
    client: AsyncOpenAI,
    trend: TrendCycle,
    *,
    model: str,
    output_dir: Path,
    overwrite: bool = False,
) -> Path:
    output_path = output_dir / f"{slugify(trend.trend)}.json"
    if has_completed_output(output_path) and not overwrite:
        log(f"SKIP existing completed file for '{trend.trend}': {output_path}")
        return output_path
    if output_path.exists() and not overwrite:
        log(
            f"RECOVER regenerating incomplete file for '{trend.trend}' "
            f"({incomplete_output_reason(output_path)}): {output_path}"
        )
    elif overwrite and output_path.exists():
        log(f"OVERWRITE requested for '{trend.trend}': {output_path}")

    log(f"START generating queries for '{trend.trend}' | count={FIXED_QUERY_COUNT}")
    
    result = await parse_with_openai(
        client,
        model=model,
        prompt=query_generation_prompt(trend.trend),
        text_format=SearchQueryList,
        max_output_tokens=max(2000, FIXED_QUERY_COUNT * 100),
    )
    
    if not isinstance(result, SearchQueryList):
        raise TypeError("Expected SearchQueryList from OpenAI response.")
    
    if len(result.queries) < FIXED_QUERY_COUNT:
        log(
            f"WARN '{trend.trend}' | expected={FIXED_QUERY_COUNT} queries | "
            f"received={len(result.queries)}"
        )

    queries = result.queries[:FIXED_QUERY_COUNT]
    
    payload = {
        "trend": asdict(trend),
        "query_count": len(queries),
        "queries": [query.model_dump() for query in queries],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)

    log(f"SAVED '{trend.trend}' | queries={len(queries)} | {output_path}")
    return output_path


async def generate_query_pipeline(
    *,
    trend_csv: Path = DEFAULT_TREND_CSV,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    model: str = DEFAULT_MODEL,
    trend_filter: str | None = None,
    limit: int | None = None,
    overwrite: bool = False,
    concurrency: int = DEFAULT_CONCURRENCY,
) -> list[Path]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to your environment or .env file.")

    trends = read_trend_cycles(trend_csv)
    log(f"Loaded {len(trends)} trend cycles from {trend_csv}")
    if trend_filter:
        trend_filter_lower = trend_filter.lower()
        trends = [trend for trend in trends if trend_filter_lower in trend.trend.lower()]
        log(f"Filtered trends by '{trend_filter}' | matches={len(trends)}")
    if limit is not None:
        trends = trends[:limit]
        log(f"Applied limit={limit} | selected={len(trends)}")

    if not trends:
        raise RuntimeError("No trends matched the requested filters.")

    semaphore = asyncio.Semaphore(max(1, concurrency))
    log(
        f"Pipeline starting | selected_trends={len(trends)} | model={model} | "
        f"concurrency={max(1, concurrency)} | queries_per_trend={FIXED_QUERY_COUNT} | overwrite={overwrite}"
    )

    async with AsyncOpenAI(api_key=api_key) as client:
        async def run_one(trend: TrendCycle) -> Path:
            async with semaphore:
                return await generate_queries_for_trend(
                    client,
                    trend,
                    model=model,
                    output_dir=output_dir,
                    overwrite=overwrite,
                )

        output_paths = await asyncio.gather(*(run_one(trend) for trend in trends))
        log(f"Pipeline complete | files={len(output_paths)}")
        return output_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"Generate {FIXED_QUERY_COUNT} async OpenAI fashion search queries per trend from trend cycles.",
    )
    parser.add_argument("--trend-csv", type=Path, default=DEFAULT_TREND_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--trend", help="Only generate queries for trends whose name contains this text.")
    parser.add_argument("--limit", type=int, help="Generate only the first N matching trends.")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    output_paths = asyncio.run(
        generate_query_pipeline(
            trend_csv=args.trend_csv,
            output_dir=args.output_dir,
            model=args.model,
            trend_filter=args.trend,
            limit=args.limit,
            overwrite=args.overwrite,
            concurrency=args.concurrency,
        )
    )
    log(f"Generated {len(output_paths)} query file(s).")


if __name__ == "__main__":
    main()

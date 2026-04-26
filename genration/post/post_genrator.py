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
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "posts"
DEFAULT_MODEL = os.getenv("OPENAI_POST_MODEL", "gpt-5.4-nano")
DEFAULT_CONCURRENCY = int(os.getenv("OPENAI_POST_CONCURRENCY", "5"))


def log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


class TrendDirection(BaseModel):
    title: str = Field(..., description="Short catchy name for the direction.")
    direction_summary: str = Field(
        ...,
        description="One or two sentences describing the content direction.",
    )
    example_post_concept: str = Field(
        ...,
        description="Concrete example of what the social post could show.",
    )
    trend_logic: str = Field(
        ...,
        description="Why this direction fits a real or plausible trend pattern.",
    )


class TrendDirectionList(BaseModel):
    directions: list[TrendDirection]


class PostIdea(BaseModel):
    post_idea: str = Field(
        ...,
        description="A 2-3 line practical social media post concept.",
    )


class PostIdeaList(BaseModel):
    post_ideas: list[PostIdea]


class DirectionPostPlan(TrendDirection):
    post_count: int = Field(..., description="Number of post ideas included for this direction.")
    post_ideas: list[PostIdea]


class TrendPostPlan(BaseModel):
    directions: list[DirectionPostPlan]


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


def direction_count_for_cycle(cycle_length: int) -> int:
    return max(1, cycle_length // 10 + 1)


def distribute_post_counts(total_posts: int, buckets: int) -> list[int]:
    if total_posts <= 0:
        return []
    buckets = max(1, min(total_posts, buckets))
    base_count, extra = divmod(total_posts, buckets)
    return [base_count + (1 if index < extra else 0) for index in range(buckets)]


def has_completed_output(output_path: Path) -> bool:
    if not output_path.exists() or output_path.stat().st_size == 0:
        return False

    try:
        with output_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
    except json.JSONDecodeError:
        return False

    return bool(payload.get("trend")) and payload.get("generated_post_count", 0) > 0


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
    if payload.get("generated_post_count", 0) <= 0:
        return "generated_post_count is missing or zero"
    return "file is complete"


def direction_prompt(direction_count: int, trend: str) -> str:
    return f"""
<SYSTEM_PROMPT>
  <ROLE>
    You are a fashion social media trend ideation assistant.
  </ROLE>

  <OBJECTIVE>
    Generate {direction_count} distinct post directions for this fashion trend:
    "{trend}"
  </OBJECTIVE>

  <OUTPUT_REQUIREMENTS>
    Each direction must:
    - represent a different trend angle
    - feel realistic for Instagram, TikTok, Pinterest, reels, or short-form fashion content
    - be specific, usable, and content-creator-friendly
    - reflect a plausible trend behavior, styling shift, cultural moment, seasonal interest, or audience preference
    - stay relevant to the given trend

    Avoid:
    - repeating the same idea in slightly different words
    - overly generic suggestions
    - random aesthetics unrelated to the input
    - unrealistic or forced trends
  </OUTPUT_REQUIREMENTS>

  <FORMAT>
    Return exactly {direction_count} directions.
    For each direction, provide:
    1. title
    2. direction_summary
    3. example_post_concept
    4. trend_logic
  </FORMAT>

  <STYLE_GUIDELINES>
    - Be concise but insightful
    - Be trend-aware and fashion-literate
    - Use clean and clear language
    - Make each direction feel distinct
    - Keep the output practical for content generation
  </STYLE_GUIDELINES>
</SYSTEM_PROMPT>
""".strip()


def post_idea_prompt(post_count: int, direction: TrendDirection) -> str:
    return f"""
<SYSTEM_PROMPT>
  <ROLE>
    You are a social media post concept generator for fashion and lifestyle trends.
  </ROLE>

  <TASK>
    Generate exactly {post_count} social media post ideas that follow this strategic direction.
  </TASK>

  <TREND_DIRECTION>
    <TITLE>{direction.title}</TITLE>
    <DIRECTION_SUMMARY>{direction.direction_summary}</DIRECTION_SUMMARY>
    <EXAMPLE_POST_CONCEPT>{direction.example_post_concept}</EXAMPLE_POST_CONCEPT>
    <TREND_LOGIC>{direction.trend_logic}</TREND_LOGIC>
  </TREND_DIRECTION>

  <OUTPUT_RULES>
    - Generate exactly {post_count} post ideas.
    - Each post idea must be 2 to 3 lines long.
    - Each idea should describe the actual content of the post, not just a title.
    - Mention the format when useful, such as reel, carousel, styling video, GRWM, transition reel, or outfit breakdown.
    - Keep the ideas practical, visual, and easy to execute for social media.
    - Do not repeat the same structure for every post.
    - Do not create generic fashion advice.
    - Do not copy the example post concept directly.
  </OUTPUT_RULES>

  <STYLE_GUIDE>
    <TONE>Creative, modern, social-media-native, concise.</TONE>
    <LANGUAGE>Simple English with fashion/content creator vocabulary.</LANGUAGE>
  </STYLE_GUIDE>
</SYSTEM_PROMPT>
""".strip()


def complete_trend_prompt(trend: TrendCycle, post_counts: list[int]) -> str:
    direction_plan = "\n".join(
        f"- Direction {index}: exactly {post_count} post ideas"
        for index, post_count in enumerate(post_counts, start=1)
    )
    direction_count = len(post_counts)
    total_posts = sum(post_counts)

    return f"""
<SYSTEM_PROMPT>
  <ROLE>
    You are a fast fashion social media post pipeline.
  </ROLE>

  <OBJECTIVE>
    Create a complete social media post plan for this fashion trend in one response.
  </OBJECTIVE>

  <TREND>
    <NAME>{trend.trend}</NAME>
    <START_DATE>{trend.start_date}</START_DATE>
    <PEAK_DATE>{trend.peak_date}</PEAK_DATE>
    <END_DATE>{trend.end_date}</END_DATE>
    <CYCLE_LENGTH>{trend.cycle_length}</CYCLE_LENGTH>
    <PEAK_HEIGHT>{trend.peak_height}</PEAK_HEIGHT>
    <TYPE>{trend.trend_type}</TYPE>
  </TREND>

  <DIRECTION_PLAN>
    Generate exactly {direction_count} directions.
    Generate exactly {total_posts} total post ideas.
    Never generate more than {trend.cycle_length} total post ideas.
{direction_plan}
  </DIRECTION_PLAN>

  <DIRECTION_REQUIREMENTS>
    Each direction must include:
    - title
    - direction_summary
    - example_post_concept
    - trend_logic
    - post_count
    - post_ideas
  </DIRECTION_REQUIREMENTS>

  <POST_IDEA_RULES>
    - Each post idea should be concise: 1 to 2 sentences.
    - Describe the actual content of the post, not only a title.
    - Mention the format when useful: reel, carousel, GRWM, transition reel, styling video, or outfit breakdown.
    - Keep ideas practical, visual, and easy to execute.
    - Avoid repeated ideas and generic fashion advice.
    - Keep all ideas strongly connected to the trend.
  </POST_IDEA_RULES>

  <STYLE_GUIDE>
    <TONE>Creative, modern, social-media-native, concise.</TONE>
    <LANGUAGE>Simple English with fashion/content creator vocabulary.</LANGUAGE>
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


async def generate_directions(
    client: AsyncOpenAI,
    trend: TrendCycle,
    *,
    model: str,
) -> list[TrendDirection]:
    expected_count = direction_count_for_cycle(trend.cycle_length)
    result = await parse_with_openai(
        client,
        model=model,
        prompt=direction_prompt(expected_count, trend.trend),
        text_format=TrendDirectionList,
        max_output_tokens=3500,
    )
    if not isinstance(result, TrendDirectionList):
        raise TypeError("Expected TrendDirectionList from OpenAI response.")
    if len(result.directions) < expected_count:
        raise RuntimeError(
            f"Expected {expected_count} directions for {trend.trend}, "
            f"got {len(result.directions)}."
        )
    return result.directions[:expected_count]


async def generate_post_ideas(
    client: AsyncOpenAI,
    direction: TrendDirection,
    post_count: int,
    *,
    model: str,
) -> list[PostIdea]:
    result = await parse_with_openai(
        client,
        model=model,
        prompt=post_idea_prompt(post_count, direction),
        text_format=PostIdeaList,
        max_output_tokens=max(2000, post_count * 220),
    )
    if not isinstance(result, PostIdeaList):
        raise TypeError("Expected PostIdeaList from OpenAI response.")
    if len(result.post_ideas) < post_count:
        raise RuntimeError(
            f"Expected {post_count} post ideas for {direction.title}, "
            f"got {len(result.post_ideas)}."
        )
    return result.post_ideas[:post_count]


async def generate_complete_post_plan(
    client: AsyncOpenAI,
    trend: TrendCycle,
    post_counts: list[int],
    *,
    model: str,
) -> list[dict]:
    result = await parse_with_openai(
        client,
        model=model,
        prompt=complete_trend_prompt(trend, post_counts),
        text_format=TrendPostPlan,
        max_output_tokens=min(16000, max(3500, trend.cycle_length * 140)),
    )
    if not isinstance(result, TrendPostPlan):
        raise TypeError("Expected TrendPostPlan from OpenAI response.")

    direction_payloads: list[dict] = []
    for index, (direction, target_count) in enumerate(
        zip(result.directions, post_counts),
        start=1,
    ):
        trimmed_ideas = direction.post_ideas[:target_count]
        if len(direction.post_ideas) > target_count:
            log(
                f"TRIM '{trend.trend}' direction {index} "
                f"'{direction.title}' | received={len(direction.post_ideas)} | target={target_count}"
            )
        if len(trimmed_ideas) < target_count:
            log(
                f"WARN '{trend.trend}' direction {index} "
                f"'{direction.title}' | expected={target_count} | received={len(trimmed_ideas)}"
            )

        direction_payloads.append(
            {
                "title": direction.title,
                "direction_summary": direction.direction_summary,
                "example_post_concept": direction.example_post_concept,
                "trend_logic": direction.trend_logic,
                "post_count": len(trimmed_ideas),
                "post_ideas": [idea.model_dump() for idea in trimmed_ideas],
            }
        )

    if len(result.directions) < len(post_counts):
        log(
            f"WARN '{trend.trend}' | expected_directions={len(post_counts)} | "
            f"received_directions={len(result.directions)}"
        )

    return direction_payloads


async def generate_posts_for_trend(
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

    direction_count = direction_count_for_cycle(trend.cycle_length)
    post_counts = distribute_post_counts(trend.cycle_length, direction_count)
    log(
        f"START trend '{trend.trend}' | cycle_length={trend.cycle_length} | "
        f"directions={direction_count} | posts={sum(post_counts)} | mode=single-call"
    )
    direction_payloads = await generate_complete_post_plan(
        client,
        trend,
        post_counts,
        model=model,
    )
    log(
        f"PLAN ready for '{trend.trend}' | directions={len(direction_payloads)} | "
        f"posts={sum(item['post_count'] for item in direction_payloads)}"
    )

    payload = {
        "trend": asdict(trend),
        "direction_count": len(direction_payloads),
        "cycle_length": trend.cycle_length,
        "generated_post_count": sum(item["post_count"] for item in direction_payloads),
        "directions": direction_payloads,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)

    log(f"SAVED '{trend.trend}' | post_ideas={payload['generated_post_count']} | {output_path}")
    return output_path


async def generate_post_pipeline(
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
        f"concurrency={max(1, concurrency)} | overwrite={overwrite}"
    )

    async with AsyncOpenAI(api_key=api_key) as client:
        async def run_one(trend: TrendCycle) -> Path:
            async with semaphore:
                return await generate_posts_for_trend(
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
        description="Generate async OpenAI fashion post ideas from trend cycles.",
    )
    parser.add_argument("--trend-csv", type=Path, default=DEFAULT_TREND_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--trend", help="Only generate trends whose name contains this text.")
    parser.add_argument("--limit", type=int, help="Generate only the first N matching trends.")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    output_paths = asyncio.run(
        generate_post_pipeline(
            trend_csv=args.trend_csv,
            output_dir=args.output_dir,
            model=args.model,
            trend_filter=args.trend,
            limit=args.limit,
            overwrite=args.overwrite,
            concurrency=args.concurrency,
        )
    )
    log(f"Generated {len(output_paths)} trend file(s).")


if __name__ == "__main__":
    main()

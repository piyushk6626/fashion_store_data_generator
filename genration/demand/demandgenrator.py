"""
Batch demand generator.

For every query file in ``postgenration/query/``:
  1. Embed each query (Gemini ``gemini-embedding-001`` / ``RETRIEVAL_QUERY``).
  2. Run dot-product vector search against the correct gender corpus
     (``female.json`` / ``male.json``).
  3. Sum per-query scores per product to obtain ``score_i`` for every
     product in that trend (negative sums clipped to 0).
  4. Spread a per-day demand onto each product using the squared-ratio
     relative-scoring formula driven by ``trendgenration/trend.json``:

         demand_contribution(i, d) += v_d * (score_i / top_score) ** 2

     where ``v_d`` is the trend's value on date ``d`` and ``top_score`` is
     the maximum ``score_i`` across both corpora for that trend.

Finally a constant base demand (default ``20``) is added to every cell and
the whole ``(N, T)`` matrix is written to a single compressed ``.npz`` with
aligned ``ids``, ``gender`` and ``dates`` arrays.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


def log(msg: str = "") -> None:
    """Print with an immediate flush so progress is visible in real time."""
    print(msg, flush=True)
    sys.stdout.flush()

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_FEMALE_CORPUS = ROOT_DIR / "female.json"
DEFAULT_MALE_CORPUS = ROOT_DIR / "male.json"
DEFAULT_QUERY_DIR = ROOT_DIR / "postgenration" / "query"
DEFAULT_TREND_JSON = ROOT_DIR / "trendgenration" / "trend.json"
DEFAULT_OUTPUT_FILE = Path(__file__).resolve().parent / "demand.npz"
DEFAULT_EMBEDDING_CACHE = Path(__file__).resolve().parent / ".embedding_cache.json"

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 1536
DEFAULT_BASE_DEMAND = 20.0


# ---------------------------------------------------------------------------
# Gemini embedding (with on-disk cache)
# ---------------------------------------------------------------------------

def get_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing from environment / .env file.")
    return genai.Client(api_key=api_key)


def load_embedding_cache(path: Path) -> dict[str, list[float]]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError):
        return {}


def save_embedding_cache(path: Path, cache: dict[str, list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(cache, fh)
    tmp.replace(path)


def embed_query(
    client: genai.Client,
    text: str,
    cache: dict[str, list[float]],
) -> tuple[np.ndarray, bool]:
    """Return ``(vector, was_cache_hit)``."""
    cached = cache.get(text)
    if cached is not None and len(cached) == EMBEDDING_DIM:
        return np.asarray(cached, dtype=np.float32), True

    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            output_dimensionality=EMBEDDING_DIM,
            task_type="RETRIEVAL_QUERY",
        ),
    )
    values = list(result.embeddings[0].values)
    cache[text] = values
    return np.asarray(values, dtype=np.float32), False


# ---------------------------------------------------------------------------
# Corpus + global product index
# ---------------------------------------------------------------------------

def load_corpus(path: Path) -> tuple[list[dict], np.ndarray]:
    """Return ``(products, matrix)`` where ``matrix`` has shape ``(N, EMBEDDING_DIM)``.

    Products without a valid ``vector`` are silently dropped.
    """
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    products: list[dict] = []
    raw_vectors: list[list[float]] = []

    for item in raw:
        vec = item.get("vector")
        if not isinstance(vec, list) or len(vec) != EMBEDDING_DIM:
            continue
        products.append(item)
        raw_vectors.append(vec)

    vectors = np.asarray(raw_vectors, dtype=np.float32)
    return products, vectors


def build_global_index(
    female_products: list[dict],
    male_products: list[dict],
) -> tuple[np.ndarray, np.ndarray, dict[str, slice]]:
    """Concatenate female + male products into a single global index.

    Returns:
        ids:   ``(N,)`` object array of product IDs
        gender: ``(N,)`` object array of ``"female"``/``"male"``
        slots:  ``{"female": slice, "male": slice}`` into the global arrays
    """
    n_f = len(female_products)
    n_m = len(male_products)
    n = n_f + n_m

    ids = np.empty(n, dtype=object)
    gender = np.empty(n, dtype=object)

    for i, product in enumerate(female_products):
        ids[i] = str(product.get("id", f"female_{i}"))
        gender[i] = "female"

    for j, product in enumerate(male_products):
        ids[n_f + j] = str(product.get("id", f"male_{j}"))
        gender[n_f + j] = "male"

    slots = {
        "female": slice(0, n_f),
        "male": slice(n_f, n),
    }
    return ids, gender, slots


# ---------------------------------------------------------------------------
# Trend timeseries loading
# ---------------------------------------------------------------------------

def _parse_trend_date(date_str: str) -> datetime:
    return datetime.strptime(date_str, "%m-%d-%Y")


def load_trend_timeseries(
    trend_json_path: Path,
) -> tuple[list[str], dict[str, int], dict[str, dict[str, float]]]:
    """Load ``trend.json`` and build lookup structures.

    Returns:
        dates:       list of date strings (``M-D-YYYY``) sorted chronologically
        date_to_col: ``date_str -> column_index``
        trend_series: ``trend_name_lower -> {date_str: value}``
    """
    with trend_json_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    dates = sorted(raw.keys(), key=_parse_trend_date)
    date_to_col = {d: idx for idx, d in enumerate(dates)}

    trend_series: dict[str, dict[str, float]] = {}
    for date_str, entries in raw.items():
        for entry in entries:
            name = entry.get("trend")
            if not name:
                continue
            key = name.strip().lower()
            value = float(entry.get("value", 0.0))
            trend_series.setdefault(key, {})[date_str] = value

    return dates, date_to_col, trend_series


# ---------------------------------------------------------------------------
# Per-trend score aggregation + demand contribution
# ---------------------------------------------------------------------------

def dot_product_search(
    query_vec: np.ndarray,
    corpus_vectors: np.ndarray,
) -> np.ndarray:
    return corpus_vectors @ query_vec


def process_query_file(
    query_file: Path,
    *,
    client: genai.Client,
    embedding_cache: dict[str, list[float]],
    female_vectors: np.ndarray,
    male_vectors: np.ndarray,
    slots: dict[str, slice],
    global_n: int,
    file_idx: int,
    total_files: int,
) -> tuple[str, np.ndarray, int, int] | None:
    """Return ``(trend_name, score_vec, cache_hits, cache_misses)``.

    ``score_vec`` has shape ``(global_n,)`` and contains the clipped sum of
    dot-product scores per product. Female queries only touch the female
    rows of the global vector; male queries only the male rows.

    Returns ``None`` if the file is malformed / has no usable queries.
    """
    with query_file.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    trend_meta = payload.get("trend") or {}
    trend_name = trend_meta.get("trend")
    queries = payload.get("queries") or []
    if not trend_name or not queries:
        return None

    log(
        f"  [{file_idx}/{total_files}] {query_file.name} "
        f"trend='{trend_name}' queries={len(queries)}"
    )

    score_vec = np.zeros(global_n, dtype=np.float32)
    cache_hits = 0
    cache_misses = 0

    for q_idx, query_item in enumerate(queries, start=1):
        query_text = query_item.get("query")
        gender = (query_item.get("gender") or "").lower()
        if not query_text or gender not in slots:
            log(f"      - skip query {q_idx} (missing text or gender)")
            continue

        t0 = time.perf_counter()
        query_vec, was_hit = embed_query(client, query_text, embedding_cache)
        embed_ms = (time.perf_counter() - t0) * 1000.0
        if was_hit:
            cache_hits += 1
        else:
            cache_misses += 1

        t0 = time.perf_counter()
        if gender == "male":
            scores = dot_product_search(query_vec, male_vectors)
        else:
            scores = dot_product_search(query_vec, female_vectors)
        search_ms = (time.perf_counter() - t0) * 1000.0

        score_vec[slots[gender]] += scores.astype(np.float32, copy=False)

        log(
            f"      - q{q_idx}/{len(queries)} [{gender:<6}] "
            f"'{query_text[:60]}' "
            f"embed={embed_ms:6.1f}ms ({'hit' if was_hit else 'miss'}) "
            f"search={search_ms:5.1f}ms "
            f"top_score={float(scores.max()):.4f}"
        )

    np.maximum(score_vec, 0.0, out=score_vec)
    return trend_name, score_vec, cache_hits, cache_misses


def apply_trend_contribution(
    demand: np.ndarray,
    score_vec: np.ndarray,
    trend_name: str,
    trend_series: dict[str, dict[str, float]],
    date_to_col: dict[str, int],
) -> bool:
    """Add this trend's contribution into ``demand`` in place.

    Returns ``True`` when the trend had at least one day in ``trend.json``.
    """
    series = trend_series.get(trend_name.strip().lower())
    if not series:
        return False

    top_score = float(score_vec.max()) if score_vec.size else 0.0
    if top_score <= 0.0:
        return True

    normalised = (score_vec / top_score).astype(np.float32)
    squared = normalised * normalised

    for date_str, value in series.items():
        col = date_to_col.get(date_str)
        if col is None or value <= 0.0:
            continue
        demand[:, col] += squared * np.float32(value)

    return True


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_batch_demand(
    *,
    query_dir: Path,
    female_corpus: Path,
    male_corpus: Path,
    trend_json: Path,
    output_path: Path,
    base_demand: float,
    embedding_cache_path: Path,
    limit: int | None,
) -> None:
    run_start = time.perf_counter()

    log("=" * 78)
    log("Batch demand generator")
    log("=" * 78)

    log(f"[1/5] Loading female corpus: {female_corpus}")
    t0 = time.perf_counter()
    female_products, female_vectors = load_corpus(female_corpus)
    log(
        f"      -> {len(female_products)} products, "
        f"vectors={female_vectors.shape} in {time.perf_counter() - t0:.1f}s"
    )

    log(f"[2/5] Loading male corpus:   {male_corpus}")
    t0 = time.perf_counter()
    male_products, male_vectors = load_corpus(male_corpus)
    log(
        f"      -> {len(male_products)} products, "
        f"vectors={male_vectors.shape} in {time.perf_counter() - t0:.1f}s"
    )

    ids, gender_arr, slots = build_global_index(female_products, male_products)
    global_n = ids.shape[0]
    log(
        f"      global index: N={global_n} "
        f"(female={slots['female'].stop - slots['female'].start}, "
        f"male={slots['male'].stop - slots['male'].start})"
    )

    log(f"[3/5] Loading trend timeseries: {trend_json}")
    t0 = time.perf_counter()
    dates, date_to_col, trend_series = load_trend_timeseries(trend_json)
    t_dim = len(dates)
    log(
        f"      -> {t_dim} dates ({dates[0]} .. {dates[-1]}), "
        f"{len(trend_series)} distinct trends "
        f"in {time.perf_counter() - t0:.1f}s"
    )

    log(f"[4/5] Allocating demand matrix of shape ({global_n}, {t_dim}) float32 "
        f"(~{global_n * t_dim * 4 / 1e6:.1f} MB)")
    demand = np.zeros((global_n, t_dim), dtype=np.float32)

    query_files = sorted(query_dir.glob("*.json"))
    if limit is not None:
        query_files = query_files[:limit]
    log(f"[5/5] Processing {len(query_files)} query files from {query_dir}")

    client = get_gemini_client()
    embedding_cache = load_embedding_cache(embedding_cache_path)
    log(
        f"      Gemini client ready; embedding cache has "
        f"{len(embedding_cache)} entries at {embedding_cache_path}"
    )

    last_cache_size = len(embedding_cache)
    missing_trends: list[str] = []
    total_hits = 0
    total_misses = 0
    processed = 0

    for idx, query_file in enumerate(query_files, start=1):
        file_start = time.perf_counter()
        try:
            result = process_query_file(
                query_file,
                client=client,
                embedding_cache=embedding_cache,
                female_vectors=female_vectors,
                male_vectors=male_vectors,
                slots=slots,
                global_n=global_n,
                file_idx=idx,
                total_files=len(query_files),
            )
        except Exception as exc:  # noqa: BLE001
            log(f"  [{idx}/{len(query_files)}] {query_file.name}: ERROR {exc}")
            continue

        if result is None:
            log(f"  [{idx}/{len(query_files)}] {query_file.name}: skipped (empty)")
            continue

        trend_name, score_vec, hits, misses = result
        total_hits += hits
        total_misses += misses

        t0 = time.perf_counter()
        had_series = apply_trend_contribution(
            demand, score_vec, trend_name, trend_series, date_to_col
        )
        apply_ms = (time.perf_counter() - t0) * 1000.0
        if not had_series:
            missing_trends.append(trend_name)

        top = float(score_vec.max()) if score_vec.size else 0.0
        nonzero = int(np.count_nonzero(score_vec))
        log(
            f"    => done: top_score={top:.4f} nonzero_products={nonzero} "
            f"{'ok' if had_series else 'NO-SERIES'} "
            f"apply={apply_ms:5.1f}ms total={time.perf_counter() - file_start:.2f}s "
            f"(cache hits={hits} miss={misses})"
        )
        processed += 1

        if len(embedding_cache) != last_cache_size:
            save_embedding_cache(embedding_cache_path, embedding_cache)
            log(
                f"      (flushed embedding cache -> {len(embedding_cache)} entries)"
            )
            last_cache_size = len(embedding_cache)

    log("")
    log(
        f"Processed {processed}/{len(query_files)} query files "
        f"(embed hits={total_hits}, misses={total_misses})"
    )

    log(f"Adding baseline demand of {base_demand} to every cell...")
    demand += np.float32(base_demand)

    if missing_trends:
        log(
            f"WARNING: {len(missing_trends)} trends had no matching series "
            f"in trend.json (contributed 0). First few: {missing_trends[:5]}"
        )

    log(
        f"Demand stats: min={demand.min():.3f} max={demand.max():.3f} "
        f"mean={demand.mean():.3f}"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    log(f"Writing .npz -> {output_path}")
    t0 = time.perf_counter()
    np.savez_compressed(
        output_path,
        ids=ids,
        gender=gender_arr,
        dates=np.array(dates, dtype=object),
        demand=demand,
    )
    size_mb = output_path.stat().st_size / 1e6
    log(
        f"  wrote {size_mb:.2f} MB in {time.perf_counter() - t0:.1f}s "
        f"(shape={demand.shape}, dtype={demand.dtype})"
    )
    log(f"Total runtime: {time.perf_counter() - run_start:.1f}s")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run dot-product vector search for every query file in "
            "postgenration/query/ and write a single demand .npz"
        ),
    )
    parser.add_argument("--query-dir", type=Path, default=DEFAULT_QUERY_DIR)
    parser.add_argument("--female-corpus", type=Path, default=DEFAULT_FEMALE_CORPUS)
    parser.add_argument("--male-corpus", type=Path, default=DEFAULT_MALE_CORPUS)
    parser.add_argument("--trend-json", type=Path, default=DEFAULT_TREND_JSON)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument(
        "--base-demand",
        type=float,
        default=DEFAULT_BASE_DEMAND,
        help="Constant baseline added to every (product, day) cell.",
    )
    parser.add_argument(
        "--embedding-cache",
        type=Path,
        default=DEFAULT_EMBEDDING_CACHE,
        help="JSON file used to memoize Gemini query embeddings across runs.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of query files to process (debug).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_batch_demand(
        query_dir=args.query_dir,
        female_corpus=args.female_corpus,
        male_corpus=args.male_corpus,
        trend_json=args.trend_json,
        output_path=args.output,
        base_demand=args.base_demand,
        embedding_cache_path=args.embedding_cache,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import numpy as np


DEFAULT_DEMAND_FILE = Path(__file__).resolve().parent / "demand_modified.npz"
DEFAULT_PLOT_DIR = Path(__file__).resolve().parent / "plots_modified"
PERCENTILE_POINTS = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]


def format_number(value: float) -> str:
    return f"{value:,.4f}".rstrip("0").rstrip(".")


def get_finite_values(values: np.ndarray) -> np.ndarray:
    flattened_values = values.astype(float).ravel()
    return flattened_values[np.isfinite(flattened_values)]


def print_array_stats(label: str, values: np.ndarray) -> None:
    finite_values = get_finite_values(values)

    if finite_values.size == 0:
        print(f"\n{label}: no finite numeric values found")
        return

    percentiles = np.percentile(finite_values, PERCENTILE_POINTS)
    zero_count = int(np.count_nonzero(finite_values == 0))
    nonzero_count = int(np.count_nonzero(finite_values))

    print(f"\n{label}")
    print("-" * len(label))
    print(f"count: {finite_values.size:,}")
    print(f"mean: {format_number(float(np.mean(finite_values)))}")
    print(f"median: {format_number(float(np.median(finite_values)))}")
    print(f"std dev: {format_number(float(np.std(finite_values)))}")
    print(f"variance: {format_number(float(np.var(finite_values)))}")
    print(f"sum: {format_number(float(np.sum(finite_values)))}")
    print(f"min: {format_number(float(percentiles[0]))}")
    print(f"max: {format_number(float(percentiles[-1]))}")
    print(f"zero values: {zero_count:,}")
    print(f"non-zero values: {nonzero_count:,}")
    for point, percentile in zip(PERCENTILE_POINTS, percentiles):
        print(f"p{point}: {format_number(float(percentile))}")


def print_percentile_table(label: str, values: np.ndarray) -> None:
    finite_values = get_finite_values(values)

    if finite_values.size == 0:
        print(f"\n{label}: no finite numeric values found")
        return

    percentiles = np.percentile(finite_values, PERCENTILE_POINTS)

    print(f"\n{label} Percentile Table")
    print("-" * (len(label) + 17))
    print("percentile | value | meaning")
    for point, percentile in zip(PERCENTILE_POINTS, percentiles):
        if point == 25:
            meaning = "25% of values are at or below this"
        elif point == 50:
            meaning = "middle value / median"
        elif point == 75:
            meaning = "75% of values are at or below this"
        else:
            meaning = f"{point}% of values are at or below this"
        print(f"p{point:<3}       | {format_number(float(percentile)):<12} | {meaning}")


def print_top_products(ids: np.ndarray, gender: np.ndarray, demand: np.ndarray, limit: int) -> None:
    product_total_demand = np.sum(demand, axis=1)
    top_indices = np.argsort(product_total_demand)[-limit:][::-1]

    print(f"\nTop {limit} Products By Total Demand")
    print("---------------------------------")
    for rank, index in enumerate(top_indices, start=1):
        product_id = ids[index]
        product_gender = gender[index]
        total_demand = product_total_demand[index]
        mean_demand = np.mean(demand[index])
        median_demand = np.median(demand[index])
        print(
            f"{rank}. id={product_id} gender={product_gender} "
            f"total={format_number(float(total_demand))} "
            f"mean={format_number(float(mean_demand))} "
            f"median={format_number(float(median_demand))}"
        )


def print_top_dates(dates: np.ndarray, demand: np.ndarray, limit: int) -> None:
    date_total_demand = np.sum(demand, axis=0)
    top_indices = np.argsort(date_total_demand)[-limit:][::-1]

    print(f"\nTop {limit} Dates By Total Demand")
    print("------------------------------")
    for rank, index in enumerate(top_indices, start=1):
        date = dates[index]
        total_demand = date_total_demand[index]
        mean_demand = np.mean(demand[:, index])
        median_demand = np.median(demand[:, index])
        print(
            f"{rank}. date={date} "
            f"total={format_number(float(total_demand))} "
            f"mean={format_number(float(mean_demand))} "
            f"median={format_number(float(median_demand))}"
        )


def save_histogram(values: np.ndarray, title: str, xlabel: str, output_path: Path) -> None:
    finite_values = get_finite_values(values)

    plt.figure(figsize=(11, 6))
    plt.hist(finite_values, bins=60, color="#4c78a8", edgecolor="white")
    plt.axvline(np.mean(finite_values), color="#f58518", linestyle="--", label="mean")
    plt.axvline(np.median(finite_values), color="#54a24b", linestyle="--", label="median / p50")
    plt.axvline(np.percentile(finite_values, 25), color="#b279a2", linestyle=":", label="p25")
    plt.axvline(np.percentile(finite_values, 75), color="#e45756", linestyle=":", label="p75")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_daily_total_plot(dates: np.ndarray, daily_totals: np.ndarray, output_path: Path) -> None:
    x_values = np.arange(daily_totals.size)

    plt.figure(figsize=(13, 6))
    plt.plot(x_values, daily_totals, color="#4c78a8", linewidth=2)
    plt.axhline(np.mean(daily_totals), color="#f58518", linestyle="--", label="mean")
    plt.axhline(np.median(daily_totals), color="#54a24b", linestyle="--", label="median / p50")
    plt.title("Total Demand Across All Products By Day")
    plt.xlabel("date")
    plt.ylabel("total demand")
    tick_step = max(1, len(dates) // 12)
    plt.xticks(x_values[::tick_step], dates[::tick_step], rotation=45, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_all_products_line_plot(
    ids: np.ndarray,
    dates: np.ndarray,
    demand: np.ndarray,
    output_path: Path,
    title: str,
    ylabel: str,
) -> None:
    x_values = np.arange(demand.shape[1])
    id_order = np.argsort(ids.astype(str))
    product_color_rank = np.empty_like(id_order)
    product_color_rank[id_order] = np.arange(id_order.size)
    normalized_colors = product_color_rank / max(1, id_order.size - 1)

    points = np.stack(
        [
            np.broadcast_to(x_values, demand.shape),
            demand,
        ],
        axis=2,
    )
    line_segments = LineCollection(
        points,
        cmap="rainbow",
        norm=Normalize(vmin=0, vmax=1),
        linewidths=0.45,
        alpha=0.16,
    )
    line_segments.set_array(normalized_colors)

    fig, axis = plt.subplots(figsize=(16, 9))
    axis.add_collection(line_segments)
    axis.set_xlim(float(x_values.min()), float(x_values.max()))
    y_min = float(np.min(demand))
    y_max = float(np.max(demand))
    y_padding = max((y_max - y_min) * 0.03, 0.01)
    axis.set_ylim(y_min - y_padding, y_max + y_padding)
    axis.plot(
        x_values,
        np.median(demand, axis=0),
        color="black",
        linewidth=3,
        label="daily median across products",
    )
    axis.plot(
        x_values,
        np.percentile(demand, 75, axis=0),
        color="white",
        linewidth=2.5,
        label="daily p75 across products",
    )
    axis.plot(
        x_values,
        np.percentile(demand, 25, axis=0),
        color="#222222",
        linewidth=2,
        linestyle="--",
        label="daily p25 across products",
    )
    colorbar = fig.colorbar(line_segments, ax=axis, pad=0.01)
    colorbar.set_label("product ID order in rainbow gradient")
    axis.set_title(title)
    axis.set_xlabel("date")
    axis.set_ylabel(ylabel)
    tick_step = max(1, len(dates) // 12)
    axis.set_xticks(x_values[::tick_step])
    axis.set_xticklabels(dates[::tick_step], rotation=45, ha="right")
    axis.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def normalize_max_to_100(demand: np.ndarray) -> np.ndarray:
    max_demand = float(np.max(demand))

    if max_demand <= 0:
        return np.zeros_like(demand, dtype=float)

    return demand / max_demand * 200


def save_top_products_bar(
    ids: np.ndarray,
    gender: np.ndarray,
    product_totals: np.ndarray,
    limit: int,
    output_path: Path,
) -> None:
    top_indices = np.argsort(product_totals)[-limit:][::-1]
    labels = [f"{ids[index]}\n{gender[index]}" for index in top_indices]
    values = product_totals[top_indices]

    plt.figure(figsize=(13, 7))
    plt.bar(labels, values, color="#72b7b2")
    plt.title(f"Top {limit} Products By Total Demand")
    plt.xlabel("product id / gender")
    plt.ylabel("total demand")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_boxplot(product_totals: np.ndarray, daily_totals: np.ndarray, output_path: Path) -> None:
    plt.figure(figsize=(10, 6))
    plt.boxplot(
        [product_totals, daily_totals],
        labels=["total per product", "total per day"],
        showmeans=True,
    )
    plt.title("Demand Spread: Product Totals vs Day Totals")
    plt.ylabel("demand")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_sample_heatmap(
    ids: np.ndarray,
    dates: np.ndarray,
    demand: np.ndarray,
    output_path: Path,
    max_products: int = 50,
) -> None:
    product_totals = np.sum(demand, axis=1)
    selected_indices = np.argsort(product_totals)[-max_products:][::-1]
    selected_demand = demand[selected_indices]

    plt.figure(figsize=(14, 8))
    plt.imshow(selected_demand, aspect="auto", cmap="viridis")
    plt.colorbar(label="demand")
    plt.title(f"Demand Heatmap For Top {len(selected_indices)} Products")
    plt.xlabel("date")
    plt.ylabel("product id")

    x_tick_step = max(1, len(dates) // 12)
    y_tick_step = max(1, len(selected_indices) // 15)
    plt.xticks(np.arange(len(dates))[::x_tick_step], dates[::x_tick_step], rotation=45, ha="right")
    plt.yticks(
        np.arange(len(selected_indices))[::y_tick_step],
        ids[selected_indices][::y_tick_step],
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_plots(
    ids: np.ndarray,
    gender: np.ndarray,
    dates: np.ndarray,
    demand: np.ndarray,
    output_dir: Path,
    top: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    product_totals = np.sum(demand, axis=1)
    daily_totals = np.sum(demand, axis=0)

    save_histogram(
        values=demand,
        title="Demand Distribution Across All Products And Days",
        xlabel="demand per product per day",
        output_path=output_dir / "01_all_demand_distribution.png",
    )
    save_histogram(
        values=product_totals,
        title="Total Demand Distribution Across Products",
        xlabel="total demand per product",
        output_path=output_dir / "02_product_total_distribution.png",
    )
    save_daily_total_plot(
        dates=dates,
        daily_totals=daily_totals,
        output_path=output_dir / "03_daily_total_demand.png",
    )
    save_all_products_line_plot(
        ids=ids,
        dates=dates,
        demand=demand,
        output_path=output_dir / "07_all_products_daily_lines.png",
        title=f"Raw Demand Lines For All {demand.shape[0]:,} Products Across All Days",
        ylabel="raw demand",
    )
    max_100_demand = normalize_max_to_100(demand)
    save_all_products_line_plot(
        ids=ids,
        dates=dates,
        demand=max_100_demand,
        output_path=output_dir / "08_all_products_max_100_lines.png",
        title="Max-Normalized Demand Lines For All Products (Maximum = 100)",
        ylabel="normalized demand (max = 100)",
    )
    save_top_products_bar(
        ids=ids,
        gender=gender,
        product_totals=product_totals,
        limit=top,
        output_path=output_dir / "04_top_products_by_demand.png",
    )
    save_boxplot(
        product_totals=product_totals,
        daily_totals=daily_totals,
        output_path=output_dir / "05_product_vs_day_boxplot.png",
    )
    save_sample_heatmap(
        ids=ids,
        dates=dates,
        demand=demand,
        output_path=output_dir / "06_top_products_heatmap.png",
    )

    print(f"\nSaved graphs to: {output_dir}")
    print("1. 01_all_demand_distribution.png")
    print("2. 02_product_total_distribution.png")
    print("3. 03_daily_total_demand.png")
    print("4. 04_top_products_by_demand.png")
    print("5. 05_product_vs_day_boxplot.png")
    print("6. 06_top_products_heatmap.png")
    print("7. 07_all_products_daily_lines.png")
    print("8. 08_all_products_max_100_lines.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze demand.npz using NumPy and Matplotlib.")
    parser.add_argument(
        "--file",
        type=Path,
        default=DEFAULT_DEMAND_FILE,
        help="Path to demand.npz.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Number of top products and dates to print.",
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=DEFAULT_PLOT_DIR,
        help="Directory where graph images will be saved.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Only print stats; do not create Matplotlib graphs.",
    )
    args = parser.parse_args()

    with np.load(args.file, allow_pickle=True) as data:
        ids = data["ids"]
        gender = data["gender"]
        dates = data["dates"]
        demand = data["demand"].astype(float)

    print(f"Loaded: {args.file}")
    print(f"products: {demand.shape[0]:,}")
    print(f"dates: {demand.shape[1]:,}")
    print(f"demand shape: {demand.shape}")

    print_percentile_table("All Product-Day Demand Values", demand)
    print_percentile_table("Total Demand Across All Days Per Product", np.sum(demand, axis=1))
    print_percentile_table("Total Demand Across All Products Per Day", np.sum(demand, axis=0))
    print_array_stats("Demand Per Product Per Date", demand)
    print_array_stats("Total Demand Per Product", np.sum(demand, axis=1))
    print_array_stats("Average Daily Demand Per Product", np.mean(demand, axis=1))
    print_array_stats("Total Demand Per Date", np.sum(demand, axis=0))
    print_array_stats("Average Product Demand Per Date", np.mean(demand, axis=0))
    print_top_products(ids=ids, gender=gender, demand=demand, limit=args.top)
    print_top_dates(dates=dates, demand=demand, limit=args.top)

    if not args.no_plots:
        save_plots(
            ids=ids,
            gender=gender,
            dates=dates,
            demand=demand,
            output_dir=args.plot_dir,
            top=args.top,
        )


if __name__ == "__main__":
    main()

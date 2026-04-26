import csv
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from datetime import datetime
import matplotlib.dates as mdates


def plot_daily_trends(csv_path: str) -> None:
    """
    Plot daily trend scores and active trend counts from CSV.
    
    Args:
        csv_path: Path to the daily trend summary CSV file
    """
    # Read data from CSV
    dates = []
    scores = []
    trend_counts = []
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            date_obj = datetime.strptime(row['Date'], "%m-%d-%Y")
            dates.append(date_obj)
            scores.append(float(row['Total_Trend_Score']))
            trend_counts.append(int(row['Active_Trends_Count']))
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
    fig.suptitle('Fashion Trend Activity - 2026', fontsize=16, fontweight='bold')
    
    # Plot 1: Total Trend Score
    ax1.plot(dates, scores, linewidth=2, color='#2E86AB', alpha=0.8)
    ax1.fill_between(dates, scores, alpha=0.3, color='#2E86AB')
    ax1.set_ylabel('Total Trend Score', fontsize=12, fontweight='bold')
    ax1.set_title('Daily Total Trend Score', fontsize=14, pad=10)
    ax1.grid(True, alpha=0.3, linestyle='--')
    
    # Highlight peak day
    max_score_idx = scores.index(max(scores))
    ax1.plot(dates[max_score_idx], scores[max_score_idx], 'ro', markersize=10, 
             label=f'Peak: {scores[max_score_idx]:.2f} on {dates[max_score_idx].strftime("%m-%d-%Y")}')
    ax1.legend(loc='upper left', fontsize=10)
    
    # Format x-axis for first plot
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax1.xaxis.set_major_locator(mdates.MonthLocator())
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Plot 2: Active Trends Count
    ax2.plot(dates, trend_counts, linewidth=2, color='#A23B72', alpha=0.8)
    ax2.fill_between(dates, trend_counts, alpha=0.3, color='#A23B72')
    ax2.set_xlabel('Date', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Number of Active Trends', fontsize=12, fontweight='bold')
    ax2.set_title('Daily Active Trends Count', fontsize=14, pad=10)
    ax2.grid(True, alpha=0.3, linestyle='--')
    
    # Highlight peak day
    max_count_idx = trend_counts.index(max(trend_counts))
    ax2.plot(dates[max_count_idx], trend_counts[max_count_idx], 'ro', markersize=10,
             label=f'Peak: {trend_counts[max_count_idx]} trends on {dates[max_count_idx].strftime("%m-%d-%Y")}')
    ax2.legend(loc='upper left', fontsize=10)
    
    # Format x-axis for second plot
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax2.xaxis.set_major_locator(mdates.MonthLocator())
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Adjust layout
    plt.tight_layout()
    
    # Save the plot
    output_path = csv_path.replace('.csv', '_plot.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Plot saved to: {output_path}")
    
    # Close the figure to free memory
    plt.close()
    
    # Print statistics
    print(f"\n📊 Statistics:")
    print(f"  Total days plotted: {len(dates)}")
    print(f"  Score range: {min(scores):.2f} to {max(scores):.2f}")
    print(f"  Average daily score: {sum(scores)/len(scores):.2f}")
    print(f"  Trends count range: {min(trend_counts)} to {max(trend_counts)}")
    print(f"  Average active trends: {sum(trend_counts)/len(trend_counts):.1f}")


if __name__ == "__main__":
    csv_file = "trendgenration/daily_trend_summary.csv"
    plot_daily_trends(csv_file)

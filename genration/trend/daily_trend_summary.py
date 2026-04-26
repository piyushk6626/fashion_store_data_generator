import json
import csv
from datetime import datetime


def generate_daily_summary(json_path: str, output_csv_path: str) -> None:
    """
    Generate a CSV summary with daily total trend scores.
    
    Args:
        json_path: Path to the trend JSON file
        output_csv_path: Path to save the output CSV file
    """
    # Read the trend JSON file
    with open(json_path, 'r', encoding='utf-8') as f:
        daily_trends = json.load(f)
    
    # Calculate daily totals
    daily_summary = []
    
    for date_str, trends in daily_trends.items():
        # Calculate total score for the day
        total_score = sum(trend['value'] for trend in trends)
        
        # Parse date for proper sorting
        date_obj = datetime.strptime(date_str, "%m-%d-%Y")
        
        daily_summary.append({
            'date': date_str,
            'date_obj': date_obj,
            'total_score': round(total_score, 2),
            'trend_count': len(trends)
        })
    
    # Sort by date
    daily_summary.sort(key=lambda x: x['date_obj'])
    
    # Write to CSV
    with open(output_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        # Write header
        writer.writerow(['Date', 'Total_Trend_Score', 'Active_Trends_Count'])
        
        # Write data
        for entry in daily_summary:
            writer.writerow([
                entry['date'],
                entry['total_score'],
                entry['trend_count']
            ])
    
    # Print statistics
    total_days = len(daily_summary)
    total_score_sum = sum(entry['total_score'] for entry in daily_summary)
    avg_daily_score = total_score_sum / total_days if total_days > 0 else 0
    max_score_day = max(daily_summary, key=lambda x: x['total_score'])
    min_score_day = min(daily_summary, key=lambda x: x['total_score'])
    
    print(f"✓ Generated daily trend summary")
    print(f"✓ Total days: {total_days}")
    print(f"✓ Average daily trend score: {avg_daily_score:.2f}")
    print(f"✓ Highest score: {max_score_day['total_score']} on {max_score_day['date']}")
    print(f"✓ Lowest score: {min_score_day['total_score']} on {min_score_day['date']}")
    print(f"✓ Output saved to: {output_csv_path}")


if __name__ == "__main__":
    json_file = "trendgenration/trend.json"
    output_file = "trendgenration/daily_trend_summary.csv"
    
    generate_daily_summary(json_file, output_file)

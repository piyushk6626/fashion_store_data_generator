import csv
import json
from datetime import datetime, timedelta
from typing import Dict, List
import math


def parse_date(date_str: str) -> datetime:
    """Parse date string to datetime object."""
    return datetime.strptime(date_str, "%Y-%m-%d")


def calculate_normal_distribution(
    current_date: datetime,
    start_date: datetime,
    peak_date: datetime,
    end_date: datetime,
    peak_height: float
) -> float:
    """
    Calculate trend value using normal distribution.
    
    Args:
        current_date: The date for which to calculate the value
        start_date: Start of the trend cycle
        peak_date: Peak date (mean of distribution)
        end_date: End of the trend cycle
        peak_height: Maximum value at peak
    
    Returns:
        Trend value for the current date
    """
    # Convert dates to days from start
    total_days = (end_date - start_date).days
    peak_day = (peak_date - start_date).days
    current_day = (current_date - start_date).days
    
    # Calculate standard deviation based on cycle length
    # Use ~1/3 of the distance from start to peak (or peak to end) as sigma
    # This ensures ~99.7% of the distribution fits within the cycle
    sigma = total_days / 6.0
    
    # Normal distribution formula
    # f(x) = (1 / (sigma * sqrt(2*pi))) * exp(-0.5 * ((x - mu) / sigma)^2)
    # Normalized so that peak value equals peak_height
    exponent = -0.5 * ((current_day - peak_day) / sigma) ** 2
    value = peak_height * math.exp(exponent)
    
    return round(value, 2)


def generate_daily_trends(csv_path: str, output_path: str) -> None:
    """
    Generate daily trend values from trend cycles CSV.
    
    Args:
        csv_path: Path to the trend cycles CSV file
        output_path: Path to save the output JSON file
    """
    # Read trend cycles from CSV
    trends = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            trends.append({
                'trend': row['Trend'],
                'start_date': parse_date(row['Trend_Start_Date']),
                'peak_date': parse_date(row['Trend_Peak_Date']),
                'end_date': parse_date(row['Trend_End_Date']),
                'peak_height': float(row['Trend_Peak_Hight']),
                'type': row['Type'],
                'cycle_length': int(row['Trend_Cycle_Length'])
            })
    
    # Generate daily values for each trend
    daily_trends: Dict[str, List[Dict[str, any]]] = {}
    
    for trend_data in trends:
        start = trend_data['start_date']
        end = trend_data['end_date']
        current = start
        
        # Generate values for each day in the trend cycle
        while current <= end:
            value = calculate_normal_distribution(
                current,
                trend_data['start_date'],
                trend_data['peak_date'],
                trend_data['end_date'],
                trend_data['peak_height']
            )
            
            # Only include values above a threshold (e.g., 0.01) to reduce noise
            if value >= 0.01:
                # Format date as M-D-YYYY
                date_key = current.strftime("%-m-%-d-%Y")
                
                if date_key not in daily_trends:
                    daily_trends[date_key] = []
                
                daily_trends[date_key].append({
                    'trend': trend_data['trend'],
                    'value': value
                })
            
            current += timedelta(days=1)
    
    # Sort dates chronologically
    sorted_dates = sorted(
        daily_trends.keys(),
        key=lambda d: datetime.strptime(d, "%m-%d-%Y")
    )
    
    # Create sorted dictionary
    sorted_daily_trends = {date: daily_trends[date] for date in sorted_dates}
    
    # Sort trends within each day by value (descending)
    for date in sorted_daily_trends:
        sorted_daily_trends[date] = sorted(
            sorted_daily_trends[date],
            key=lambda x: x['value'],
            reverse=True
        )
    
    # Save to JSON file
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(sorted_daily_trends, f, indent=4, ensure_ascii=False)
    
    print(f"✓ Generated daily trends for {len(sorted_daily_trends)} days")
    print(f"✓ Total trend cycles: {len(trends)}")
    print(f"✓ Output saved to: {output_path}")
    
    # Print some statistics
    total_trend_entries = sum(len(trends) for trends in sorted_daily_trends.values())
    print(f"✓ Total trend-day combinations: {total_trend_entries}")
    avg_trends_per_day = total_trend_entries / len(sorted_daily_trends) if sorted_daily_trends else 0
    print(f"✓ Average trends per day: {avg_trends_per_day:.1f}")


if __name__ == "__main__":
    csv_file = "trendgenration/trend_cycles_2026.csv"
    output_file = "trendgenration/trend.json"
    
    generate_daily_trends(csv_file, output_file)

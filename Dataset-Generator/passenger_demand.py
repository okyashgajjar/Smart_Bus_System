import pandas as pd
import numpy as np
import datetime

# --- Configuration ---
NUM_DAYS = 7
START_HOUR = 6
END_HOUR = 22
OUTPUT_FILE = 'ahmedabad_passenger_demand.csv'

# Define routes with stop names and a popularity factor for each stop
ROUTES = {
    'R101': [
        {'name': 'Kalupur Railway Station', 'popularity': 1.5},
        {'name': 'Lal Darwaza', 'popularity': 1.2},
        {'name': 'Paldi', 'popularity': 1.1},
        {'name': 'Nehrunagar', 'popularity': 1.0},
        {'name': 'ISCON Cross Road', 'popularity': 1.3},
        {'name': 'SG Highway', 'popularity': 1.0},
        {'name': 'Bopal', 'popularity': 1.1}
    ],
    'R102': [
        {'name': 'Maninagar', 'popularity': 1.2},
        {'name': 'Geeta Mandir', 'popularity': 1.4},
        {'name': 'Vastrapur Lake', 'popularity': 1.1},
        {'name': 'Judges Bungalow', 'popularity': 1.0},
        {'name': 'Science City', 'popularity': 1.3},
        {'name': 'Shilaj Circle', 'popularity': 0.9}
    ],
    'R103': [
        {'name': 'Gota Cross Road', 'popularity': 1.0},
        {'name': 'Sola Bridge', 'popularity': 0.9},
        {'name': 'Vadaj', 'popularity': 1.1},
        {'name': 'Ashram Road', 'popularity': 1.2},
        {'name': 'Raipur', 'popularity': 1.1},
        {'name': 'Narol', 'popularity': 1.0}
    ]
}

def generate_passenger_count(hour, day_of_week, stop_popularity):
    """
    Simulates passenger count based on time of day, day of week, and stop popularity.
    - Peak hours are 8-10 AM and 6-8 PM.
    - Weekends (Sat=5, Sun=6) have slightly different patterns.
    """
    base_count = np.random.randint(10, 30)
    
    # Time-based multiplier
    time_multiplier = 1.0
    if 8 <= hour <= 10 or 18 <= hour <= 20:
        time_multiplier = np.random.uniform(2.5, 4.0) # Morning and evening rush
    elif 11 <= hour <= 16:
        time_multiplier = np.random.uniform(0.8, 1.5) # Mid-day lull
        
    # Weekend multiplier
    weekend_multiplier = 1.0
    if day_of_week >= 5: # Saturday or Sunday
        weekend_multiplier = np.random.uniform(0.9, 1.3) # Adjust for weekend traffic
        
    # Calculate final count
    final_count = int(base_count * time_multiplier * weekend_multiplier * stop_popularity)
    return max(5, final_count) # Ensure a minimum number of passengers

def generate_data():
    """Generates the full dataset and saves it to a CSV file."""
    print("Generating passenger demand data...")
    data = []
    start_date = datetime.date.today()
    
    for day in range(NUM_DAYS):
        current_date = start_date + datetime.timedelta(days=day)
        day_of_week = current_date.weekday()
        
        for hour in range(START_HOUR, END_HOUR + 1):
            timestamp = datetime.datetime(
                current_date.year, current_date.month, current_date.day, hour
            ).strftime('%Y-%m-%d %H:%M:%S')
            
            for route_id, stops in ROUTES.items():
                for stop in stops:
                    passenger_count = generate_passenger_count(hour, day_of_week, stop['popularity'])
                    data.append({
                        'route_id': route_id,
                        'stop_name': stop['name'],
                        'timestamp': timestamp,
                        'passenger_count': passenger_count
                    })
                    
    df = pd.DataFrame(data)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Successfully generated '{OUTPUT_FILE}' with {len(df)} rows.")

if __name__ == '__main__':
    generate_data()

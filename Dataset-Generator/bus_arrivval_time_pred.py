import pandas as pd
import numpy as np

# --- Configuration ---
GPS_LOGS_FILE = 'ahmedabad_gps_logs.csv'
PASSENGER_DEMAND_FILE = 'ahmedabad_passenger_demand.csv'
OUTPUT_FILE = 'ahmedabad_training_dataset.csv'

def create_dataset():
    """
    Merges GPS logs with passenger demand data to create a unified dataset
    for machine learning model training.
    """
    print("--- Creating Enriched Training Dataset ---")
    
    # Load the datasets
    try:
        gps_df = pd.read_csv(GPS_LOGS_FILE)
        demand_df = pd.read_csv(PASSENGER_DEMAND_FILE)
    except FileNotFoundError as e:
        print(f"\nError: Could not find a required data file: {e.filename}")
        print("Please ensure 'generate_passenger_demand.py' and 'generate_gps_logs.py' have been run first.")
        return

    # --- 1. Prepare DataFrames for Merging ---
    
    # Convert timestamp strings to datetime objects for manipulation
    gps_df['timestamp'] = pd.to_datetime(gps_df['timestamp'])
    demand_df['timestamp'] = pd.to_datetime(demand_df['timestamp'])
    
    # To join demand (hourly) with GPS logs (every 15 mins), we need a common key.
    # We'll use the 'floor' of the timestamp to get the hour.
    gps_df['timestamp_hour'] = gps_df['timestamp'].dt.floor('H')
    demand_df['timestamp_hour'] = demand_df['timestamp'].dt.floor('H')
    
    # --- 2. Aggregate Passenger Demand ---
    
    # The demand data spans 7 days. For training, it's useful to know the *typical*
    # passenger count for a given stop at a certain hour.
    # We'll group by route, stop, and hour, then calculate the average passenger count.
    avg_demand_df = demand_df.groupby(['route_id', 'stop_name', 'timestamp_hour'])['passenger_count'].mean().reset_index()
    avg_demand_df.rename(columns={'passenger_count': 'avg_hourly_passenger_count'}, inplace=True)

    # --- 3. Merge the Datasets ---
    
    # We'll perform a 'left' merge, keeping all the GPS logs and adding passenger
    # data where it matches on route, stop, and the hour.
    merged_df = pd.merge(
        gps_df,
        avg_demand_df,
        on=['route_id', 'stop_name', 'timestamp_hour'],
        how='left'
    )
    
    # Fill any missing passenger counts with the overall average for that stop
    merged_df['avg_hourly_passenger_count'] = merged_df.groupby('stop_name')['avg_hourly_passenger_count'].transform(
        lambda x: x.fillna(x.mean())
    )
    # Fill any remaining NaNs with a general default (e.g., 20)
    merged_df['avg_hourly_passenger_count'].fillna(20, inplace=True)
    merged_df['avg_hourly_passenger_count'] = merged_df['avg_hourly_passenger_count'].astype(int)

    # --- 4. Feature Engineering ---

    # A very useful feature for ETA prediction is the time it took to travel from the previous stop.
    # Let's calculate that. First, we sort by bus and time.
    merged_df.sort_values(['bus_id', 'timestamp'], inplace=True)
    
    # Calculate the time difference between consecutive logs for the same bus
    merged_df['time_from_previous_stop_seconds'] = merged_df.groupby('bus_id')['timestamp'].diff().dt.total_seconds()
    
    # The first entry for each bus will be NaN, so we can fill it with 0 or a median value.
    # For simplicity, we'll fill with 0, indicating it's a starting point.
    merged_df['time_from_previous_stop_seconds'].fillna(0, inplace=True)


    # Clean up the intermediate column
    merged_df.drop(columns=['timestamp_hour'], inplace=True)
    
    # --- 5. Save the Final Dataset ---
    merged_df.to_csv(OUTPUT_FILE, index=False)
    
    print(f"\nSuccessfully created '{OUTPUT_FILE}' with {len(merged_df)} rows.")
    print("This file is now ready for training a machine learning model.")


if __name__ == '__main__':
    create_dataset()
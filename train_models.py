import pandas as pd
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import datetime

print("Starting model training process...")

# ==============================================================================
#  1. TRAIN 'bus_arrival_time_prediction_model.pkl' (ETA Model)
# ==============================================================================
print("Training ETA prediction model...")

# Load ETA training data
eta_df = pd.read_csv('Datasets/ahmedabad_training_dataset.csv')
print(f"ETA dataset shape: {eta_df.shape}")

# Convert timestamp to datetime and extract features
eta_df['timestamp'] = pd.to_datetime(eta_df['timestamp'])
eta_df['hour'] = eta_df['timestamp'].dt.hour
eta_df['day_of_week'] = eta_df['timestamp'].dt.dayofweek
eta_df['is_weekend'] = (eta_df['day_of_week'] >= 5).astype(int)

# Prepare features and target for ETA model
X_eta = eta_df[['route_id', 'stop_name', 'speed', 'avg_hourly_passenger_count', 'hour', 'day_of_week', 'is_weekend']]
y_eta = eta_df['time_from_previous_stop_seconds']

print(f"ETA Features shape: {X_eta.shape}")
print(f"ETA Target shape: {y_eta.shape}")

# Create preprocessing pipeline for ETA model
categorical_features_eta = ['route_id', 'stop_name']
preprocessor_eta = ColumnTransformer(
    transformers=[('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features_eta)],
    remainder='passthrough'
)

# Create ETA model pipeline
eta_model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor_eta),
    ('regressor', GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42
    ))
])

# Train ETA model
print("Training ETA model...")
eta_model_pipeline.fit(X_eta, y_eta)

# Evaluate ETA model
y_eta_pred = eta_model_pipeline.predict(X_eta)
eta_mae = mean_absolute_error(y_eta, y_eta_pred)
eta_rmse = np.sqrt(mean_squared_error(y_eta, y_eta_pred))
eta_r2 = r2_score(y_eta, y_eta_pred)

print(f"ETA Model Performance:")
print(f"  MAE: {eta_mae:.2f} seconds")
print(f"  RMSE: {eta_rmse:.2f} seconds")
print(f"  R²: {eta_r2:.4f}")

# Save ETA model
with open('bus_arrival_time_prediction_model.pkl', 'wb') as f:
    pickle.dump(eta_model_pipeline, f)
print("'bus_arrival_time_prediction_model.pkl' saved successfully.")

# ==============================================================================
#  2. TRAIN 'passenger_demand_predictor.pkl' (Demand Model)
# ==============================================================================
print("\nTraining Passenger Demand prediction model...")

# Load demand training data
demand_df = pd.read_csv('Datasets/ahmedabad_passenger_demand.csv')
print(f"Demand dataset shape: {demand_df.shape}")

# Convert timestamp to datetime and extract features
demand_df['timestamp'] = pd.to_datetime(demand_df['timestamp'])
demand_df['hour'] = demand_df['timestamp'].dt.hour
demand_df['day_of_week'] = demand_df['timestamp'].dt.dayofweek
demand_df['is_weekend'] = (demand_df['day_of_week'] >= 5).astype(int)

# Prepare features and target for demand model
X_demand = demand_df[['route_id', 'stop_name', 'hour', 'day_of_week', 'is_weekend']]
y_demand = demand_df['passenger_count']

print(f"Demand Features shape: {X_demand.shape}")
print(f"Demand Target shape: {y_demand.shape}")

# Create preprocessing pipeline for demand model
categorical_features_demand = ['route_id', 'stop_name']
preprocessor_demand = ColumnTransformer(
    transformers=[('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features_demand)],
    remainder='passthrough'
)

# Create demand model pipeline
demand_model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor_demand),
    ('regressor', RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42
    ))
])

# Train demand model
print("Training demand model...")
demand_model_pipeline.fit(X_demand, y_demand)

# Evaluate demand model
y_demand_pred = demand_model_pipeline.predict(X_demand)
demand_mae = mean_absolute_error(y_demand, y_demand_pred)
demand_rmse = np.sqrt(mean_squared_error(y_demand, y_demand_pred))
demand_r2 = r2_score(y_demand, y_demand_pred)

print(f"Demand Model Performance:")
print(f"  MAE: {demand_mae:.2f} passengers")
print(f"  RMSE: {demand_rmse:.2f} passengers")
print(f"  R²: {demand_r2:.4f}")

# Save demand model
with open('passenger_demand_predictor.pkl', 'wb') as f:
    pickle.dump(demand_model_pipeline, f)
print("'passenger_demand_predictor.pkl' saved successfully.")

print("\n" + "="*50)
print("Model training completed successfully!")
print("="*50)
print(f"ETA Model: MAE={eta_mae:.2f}s, RMSE={eta_rmse:.2f}s, R²={eta_r2:.4f}")
print(f"Demand Model: MAE={demand_mae:.2f}, RMSE={demand_rmse:.2f}, R²={demand_r2:.4f}")
print("="*50)

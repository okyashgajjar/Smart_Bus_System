import pickle
import pandas as pd
import datetime
import traceback
from flask import Flask, request, jsonify, render_template

# --- Initialize the Flask App ---
# By telling Flask where the templates are, it can now find your HTML files.
app = Flask(__name__, template_folder='templates')

# --- Load the Trained Models ---
print("Loading machine learning models...")
eta_model = None
demand_model = None
try:
    with open('bus_arrival_time_prediction_model.pkl', 'rb') as f:
        eta_model = pickle.load(f)
    print("ETA prediction model loaded successfully.")
    with open('passenger_demand_predictor.pkl', 'rb') as f:
        demand_model = pickle.load(f)
    print("Passenger demand model loaded successfully.")
except FileNotFoundError as e:
    print(f"CRITICAL ERROR: Model file not found. Ensure .pkl files are in the root directory. Have you run regenerate_models.py? Details: {e}")
except Exception as e:
    print(f"CRITICAL ERROR loading a model file. It might be corrupted or incompatible. Details: {e}")
print("-" * 30)

# --- Define Route and Stop Data (Single Source of Truth) ---
ROUTES_DATA = {
    'R101': ['Kalupur Railway Station', 'Lal Darwaza', 'Paldi', 'ISCON Cross Road', 'SG Highway', 'Bopal'],
    'R102': ['Maninagar', 'Geeta Mandir', 'Vastrapur Lake', 'Science City', 'Shilaj Circle'],
    'R103': ['Gota Cross Road', 'Sola Bridge', 'Vadaj', 'Ashram Road', 'Narol']
}

# --- HTML Page Routes ---
@app.route('/')
def login_page():
    return render_template('login1.html')

@app.route('/admin')
def admin_page():
    # Pass the routes data to the admin template
    return render_template('admin.html', routes_data=ROUTES_DATA)

@app.route('/dashboard')
def dashboard_page():
    # Pass the routes data to the user dashboard template
    return render_template('das.html', routes_data=ROUTES_DATA)

# --- API Route to provide data to JavaScript ---
@app.route('/api/routes', methods=['GET'])
def get_routes():
    # This endpoint provides the route data as JSON for the frontend dropdowns
    return jsonify(ROUTES_DATA)

# --- API Endpoint for Passenger Demand Prediction ---
@app.route('/predict_demand', methods=['POST'])
def predict_demand():
    if not demand_model:
        return jsonify({'error': 'Demand model is not available on the server.'}), 500
    try:
        data = request.get_json()
        ts = pd.to_datetime(data['timestamp'])
        
        prediction_data = {
            'route_id': data['route_id'],
            'stop_name': data['stop_name'],
            'hour': ts.hour,
            'day_of_week': ts.dayofweek,
            'is_weekend': int(ts.dayofweek >= 5)
        }
        
        prediction_df = pd.DataFrame([prediction_data])
        predicted_count = demand_model.predict(prediction_df)[0]
        
        return jsonify({'predicted_demand': int(round(predicted_count, 0))})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'An internal server error occurred: {e}'}), 500

# --- API Endpoint for Bus ETA Prediction ---
@app.route('/predict_eta', methods=['POST'])
def predict_eta():
    if not eta_model:
        return jsonify({'error': 'ETA model is not available on the server.'}), 500
    try:
        data = request.get_json()
        route_id = data['route_id']
        current_stop = data['current_stop']
        destination_stop = data['destination_stop']
        route_path = ROUTES_DATA.get(route_id)

        if not route_path:
            return jsonify({'error': 'Invalid Route ID'}), 400
        
        current_idx = route_path.index(current_stop)
        destination_idx = route_path.index(destination_stop)

        if current_idx >= destination_idx:
            return jsonify({'error': 'Destination must be after the current stop.'}), 400

        total_predicted_seconds = 0
        current_time = datetime.datetime.now()
        
        for i in range(current_idx, destination_idx):
            segment_start_stop = route_path[i]
            
            prediction_features_dict = {
                'route_id': route_id,
                'stop_name': segment_start_stop,
                'speed': 35,  # Using a default/average speed
                'avg_hourly_passenger_count': 40, # Using a default/average passenger count
                'hour': current_time.hour,
                'day_of_week': current_time.weekday(),
                'is_weekend': int(current_time.weekday() >= 5)
            }
            
            prediction_df = pd.DataFrame([prediction_features_dict])
            segment_prediction_seconds = eta_model.predict(prediction_df)[0]
            total_predicted_seconds += segment_prediction_seconds
        
        return jsonify({'total_seconds': total_predicted_seconds})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'An internal server error occurred: {e}'}), 500

# --- Main execution point ---
if __name__ == '__main__':
    app.run(debug=True, port=5000)
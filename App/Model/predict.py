import pandas as pd
import joblib

try:
    model = joblib.load("mlp_parking_model.pkl")
    scaler = joblib.load("scaler.pkl")
    label_encoders = joblib.load("label_encoders.pkl")
    print(" Model, Scaler, and Encoders loaded successfully.")
except Exception as e:
    print(" Error loading model or scaler:", e)
    exit()

user_input = {
    'Hour': 11,                  # Hour of the day (0–23)
    'DayOfWeek': 3,              # Monday=0, Sunday=6
    'Month': 10,                 # Month number (1–12)
    'Capacity': 300,             # Total parking capacity
    'QueueLength': 6,            # Number of vehicles waiting
    'TrafficConditionNearby': 2, # 0=Low, 1=Medium, 2=High
    'IsSpecialDay': 0,           # 0=No, 1=Yes
    'SystemCodeNumber': 4,       # Encoded parking location
    'VehicleType': 0             # Encoded vehicle type (e.g., Car)
}

input_df = pd.DataFrame([user_input])

try:
    input_scaled = scaler.transform(input_df)
except Exception as e:
    print(" Error scaling input data:", e)
    exit()

try:
    prediction = model.predict(input_scaled)[0]
    print("\n Predicted Parking Occupancy Level:", prediction)
except Exception as e:
    print(" Error making prediction:", e)

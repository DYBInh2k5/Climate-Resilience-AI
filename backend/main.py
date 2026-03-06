from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
import pickle
import os
from pydantic import BaseModel
from typing import List, Optional

app = FastAPI(title="Climate Resilience ASEAN API")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and scaler
MODEL_PATH = "models/risk_model.pkl"
SCALER_PATH = "models/scaler.pkl"
DATA_PATH = "../data/historical_weather.csv"

model = None
scaler = None

def load_resources():
    global model, scaler
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)

load_resources()

class WeatherInput(BaseModel):
    rainfall_mm: float
    temperature_c: float
    soil_moisture: float
    wind_speed_ms: float
    rain_lag_1: float = 0.0
    rain_lag_2: float = 0.0
    rain_7d_avg: float = 0.0

@app.get("/")
def read_root():
    return {"message": "Climate Resilience API is running"}

@app.get("/latest-risk")
def get_latest_risk():
    if not os.path.exists(DATA_PATH):
        raise HTTPException(status_code=404, detail="Data not found")
    
    df = pd.read_csv(DATA_PATH)
    # Get the latest entry for each city
    latest = df.groupby('city').tail(1).to_dict('records')
    
    # Calculate risk for each
    for entry in latest:
        if model and scaler:
            features = [
                entry['rainfall_mm'], 
                entry['temperature_c'], 
                entry['soil_moisture'], 
                entry['wind_speed_ms'],
                0, 0, 0 # lags (simplified for latest)
            ]
            X = scaler.transform([features])
            risk = model.predict(X)[0]
            entry['risk_score'] = float(risk)
            entry['risk_level'] = get_risk_level(risk)
        else:
            entry['risk_score'] = 0.5
            entry['risk_level'] = "UNKNOWN"
            
    return latest

def get_risk_level(score):
    if score < 0.3: return "LOW"
    if score < 0.6: return "MEDIUM"
    if score < 0.8: return "HIGH"
    return "CRITICAL"

@app.get("/city-history/{city}")
def get_city_history(city: str):
    if not os.path.exists(DATA_PATH):
        raise HTTPException(status_code=404, detail="Data not found")
    
    df = pd.read_csv(DATA_PATH)
    city_data = df[df['city'].str.lower() == city.lower()].tail(30)
    if city_data.empty:
        raise HTTPException(status_code=404, detail="City not found")
        
    return city_data.to_dict('records')

@app.post("/predict")
def predict_risk(data: WeatherInput):
    if not model or not scaler:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    features = [
        data.rainfall_mm, 
        data.temperature_c, 
        data.soil_moisture, 
        data.wind_speed_ms,
        data.rain_lag_1,
        data.rain_lag_2,
        data.rain_7d_avg
    ]
    X = scaler.transform([features])
    risk = model.predict(X)[0]
    
    return {
        "risk_score": float(risk),
        "risk_level": get_risk_level(risk)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

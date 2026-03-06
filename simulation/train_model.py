import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
import os

def create_labels(df):
    # Rule based labeling for simulation:
    # High risk if high rainfall in a short period OR high soil moisture + moderate rain
    df = df.copy()
    # Risk score (0.0 to 1.0)
    df['risk_score'] = (
        0.5 * (df['rainfall_mm'] / 150) + 
        0.3 * df['soil_moisture'] + 
        0.2 * (df['wind_speed_ms'] / 40)
    )
    df['risk_score'] = df['risk_score'].clip(0, 1)
    return df

def feature_engineering(df):
    df = df.sort_values(['city', 'date'])
    # Lag features
    df['rain_lag_1'] = df.groupby('city')['rainfall_mm'].shift(1)
    df['rain_lag_2'] = df.groupby('city')['rainfall_mm'].shift(2)
    df['rain_7d_avg'] = df.groupby('city')['rainfall_mm'].transform(lambda x: x.rolling(window=7).mean())
    
    # Fill NAs from shifts
    df = df.fillna(0)
    return df

def train():
    if not os.path.exists('data/historical_weather.csv'):
        print("Data not found. Run generate_data.py first.")
        return

    df = pd.read_csv('data/historical_weather.csv')
    df = create_labels(df)
    df = feature_engineering(df)
    
    features = ['rainfall_mm', 'temperature_c', 'soil_moisture', 'wind_speed_ms', 
                'rain_lag_1', 'rain_lag_2', 'rain_7d_avg']
    X = df[features]
    y = df['risk_score']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    print(f"Model Score: {model.score(X_test_scaled, y_test)}")
    
    os.makedirs('backend/models', exist_ok=True)
    with open('backend/models/risk_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('backend/models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
        
    print("Model and Scaler saved to backend/models/")

if __name__ == "__main__":
    train()

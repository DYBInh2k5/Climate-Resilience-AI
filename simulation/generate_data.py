import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_weather_data(city, lat, lon, days=365):
    start_date = datetime(2025, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(days)]
    
    # Simulate seasonal patterns
    # In Southeast Asia: Wet season (May-Oct), Dry season (Nov-Apr)
    # Rainfall peaks in July-September
    day_of_year = np.array([d.timetuple().tm_yday for d in dates])
    
    # Rainfall (mm) - seasonal sine wave + noise
    # Peak around day 250 (Sept)
    rainfall_base = 10 * np.sin(2 * np.pi * (day_of_year - 150) / 365) + 5
    rainfall_base = np.maximum(0, rainfall_base)
    rainfall = rainfall_base * np.random.uniform(0.5, 2.0, size=days)
    # Some extreme events
    extreme_days = np.random.choice(range(days), size=10, replace=False)
    rainfall[extreme_days] += np.random.uniform(50, 150, size=10)
    
    # Temperature (Celsius) - average 27-32
    temp = 28 + 4 * np.sin(2 * np.pi * (day_of_year - 100) / 365) + np.random.normal(0, 1, size=days)
    
    # Soil Moisture (0.0 - 1.0) - correlates with rainfall
    # soil_moisture[t] = 0.8 * soil_moisture[t-1] + 0.1 * rainfall[t]
    soil_moisture = np.zeros(days)
    soil_moisture[0] = 0.3
    for i in range(1, days):
        soil_moisture[i] = 0.9 * soil_moisture[i-1] + 0.05 * np.log1p(rainfall[i])
        soil_moisture[i] = np.clip(soil_moisture[i], 0.1, 1.0)
        
    # Wind Speed (m/s)
    wind_speed = 3 + 2 * np.random.uniform(0, 1, size=days)
    # Tropical storms
    storm_days = np.random.choice(range(days), size=5, replace=False)
    wind_speed[storm_days] += np.random.uniform(15, 30, size=5)
    
    df = pd.DataFrame({
        'date': dates,
        'city': city,
        'latitude': lat,
        'longitude': lon,
        'rainfall_mm': rainfall,
        'temperature_c': temp,
        'soil_moisture': soil_moisture,
        'wind_speed_ms': wind_speed
    })
    
    return df

def main():
    cities = [
        ('Hanoi', 21.0285, 105.8542),
        ('Ho Chi Minh City', 10.8231, 106.6297),
        ('Jakarta', -6.2088, 106.8456),
        ('Bangkok', 13.7563, 100.5018),
        ('Manila', 14.5995, 120.9842)
    ]
    
    all_data = []
    for city, lat, lon in cities:
        print(f"Generating data for {city}...")
        df = generate_weather_data(city, lat, lon)
        all_data.append(df)
        
    combined_df = pd.concat(all_data, ignore_index=True)
    
    os.makedirs('data', exist_ok=True)
    combined_df.to_csv('data/historical_weather.csv', index=False)
    print("Data saved to data/historical_weather.csv")

if __name__ == "__main__":
    main()

# Resilience AI: Data & Simulation

This directory contains the "Data Science" core of the project, including dataset generation and model training.

## 🧬 Simulation Engine (`generate_data.py`)
Since real-time historical climate data for multiple ASEAN cities is often behind paywalls or complex APIs, we use a sophisticated simulation script to:
- Model seasonal rainfall patterns typical of SE Asia (Monsoon cycles).
- Simulate soil moisture retention as a function of cumulative rainfall.
- Inject random "Tropical Storm" events with extreme wind and rainfall spikes.
- Map coordinates for Hanoi, HCMC, Jakarta, Bangkok, and Manila.

## 🧠 ML Training (`train_model.py`)
- **Model:** Random Forest Regressor.
- **Features:** Rainfall, Temperature, Soil Moisture, Wind Speed, and Lag features (7-day RA/MA).
- **Output:** A standardized Risk Score (0.0 - 1.0).
- **Export:** Saves the model and StandardScaler to `../backend/models/`.

## 🧪 Usage
```bash
# Generate data
python generate_data.py

# Train model
python train_model.py
```
This will populate the `../data/` directory and update the models in the backend.

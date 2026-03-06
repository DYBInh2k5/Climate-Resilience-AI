# Resilience AI: Backend Service

The backend is built with **FastAPI**, providing a robust and asynchronous API layer for the Climate Resilience system.

## 🚀 Features
- **FastAPI Endpoints:** RESTful API for risk scores and historical data.
- **Model Integration:** Loads trained Scikit-Learn models (`RandomForestRegressor`) for live inference.
- **Pydantic Validation:** Strict data typing for weather inputs.
- **CORS Enabled:** Ready for communication with the Next.js frontend.

## 📁 Directory Structure
- `main.py`: The entry point and API definitions.
- `models/`: Stores the serialized model (`risk_model.pkl`) and scaler (`scaler.pkl`).
- `requirements.txt`: Python dependencies.

## 🔌 API Endpoints
- `GET /`: Health check.
- `GET /latest-risk`: Returns the current risk assessment for all monitored ASEAN cities.
- `GET /city-history/{city}`: Returns historical weather trends for a specific city.
- `POST /predict`: Accepts weather parameters and returns an on-the-fly risk prediction.

## 🛠 Setup
```bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python main.py
```
The server runs on `http://localhost:8000` by default.

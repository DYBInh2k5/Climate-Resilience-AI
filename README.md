# ASEAN AI Hackathon 2026: Climate Resilience AI

![Dashboard Mockup](./mockup.png)

## 🌏 Project Overview
**Resilience AI** is an advanced climate monitoring and risk prediction system designed for the ASEAN region. Leveraging a full-stack architecture with AI-driven analysis, the platform provides real-time flood, landslide, and storm risk scores for key urban centers.

This project was built for the **Climate Change Resilience** track, focusing on bridging the gap between raw environmental data and actionable community alerts.

## 🏗 System Architecture
The system follows a professional "Engineer's Data Pipeline":

1.  **Simulation Layer (`/simulation`):** Generates synthetic climate datasets for ASEAN cities (Hanoi, HCMC, Jakarta, Bangkok, Manila) incorporating seasonal patterns and extreme weather events.
2.  **Machine Learning Layer (`/simulation`):** A Random Forest Regressor trained on historical weather time-series (Rainfall, Temp, Soil Moisture, Wind) to predict risk levels.
3.  **Backend API (`/backend`):** A high-performance FastAPI service that serves live predictions, city history, and integrates the ML model.
4.  **Frontend Dashboard (`/frontend`):** A premium Next.js dashboard featuring:
    - Glassmorphism UI with Dark Mode.
    - Interactive risk heatmaps.
    - Time-series data visualization (Recharts).
    - Emergency alert system.

## 🚦 Getting Started

### 1. Prerequisites
- Python 3.9+
- Node.js 18+
- npm

### 2. Setup Backend & ML
```bash
cd backend
python -m venv venv
.\venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/macOS
pip install -r requirements.txt

# Generate synthetic data
cd ../simulation
python generate_data.py

# Train the risk model
python train_model.py

# Run the API
cd ../backend
python main.py
```

### 3. Setup Frontend
```bash
cd frontend
npm install
npm run dev
```

## 📊 Key Features
- **Predictive Risk Scoring:** Converts multidimensional weather data into actionable levels (LOW to CRITICAL).
- **ASEAN Context:** Tailored simulation of Southeast Asian wet/dry seasonal patterns.
- **Micro-animations:** High-engagement UI with pulsing alerts and smooth transitions.
- **Scalable Design:** Ready for integration with real-world APIs like NASA EarthData or NOAA.

## 👥 Authors
Designed for the **ASEAN AI Hackathon 2026**.
- [Your Name/Team Name]
- Antigravity AI Assistant

---
*Note: This project uses synthetic data for demonstration purposes.*

# 🛣️ Smart Roadside Assistance System

> ML-powered vehicle diagnosis · severity detection · nearby service finder

---

## 📁 Project Structure

```
roadside_assist/
├── app.py                        ← Main Streamlit application
├── requirements.txt              ← Python dependencies
├── data/
│   ├── generate_dataset.py       ← Synthetic dataset generator (300 rows)
│   └── roadside_data.csv         ← Generated training dataset
├── utils/
│   ├── train_models.py           ← Trains & saves ML models
│   └── predictor.py              ← Loads models & runs predictions
└── models/
    ├── model_issue.pkl           ← Issue classifier (Decision Tree, 100% acc)
    ├── model_severity.pkl        ← Severity classifier (Random Forest, 100% acc)
    ├── model_emergency_level.pkl ← Emergency classifier (Random Forest, 97% acc)
    ├── encoders.pkl              ← Label encoders for categorical features
    └── meta.pkl                  ← Feature metadata & accuracy scores
```

---

## ⚡ Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Regenerate dataset
```bash
python data/generate_dataset.py
```

### 3. (Optional) Retrain models
```bash
python utils/train_models.py
```

### 4. Launch the app
```bash
streamlit run app.py
```

The app will open at **http://localhost:8501**

---

## 🤖 ML Models Used

| Target | Best Algorithm | Accuracy |
|---|---|---|
| Issue Detection | Decision Tree | **100%** |
| Severity Level | Random Forest | **100%** |
| Emergency Level | Random Forest | **97%** |

All three classifiers are trained and evaluated via `train_models.py`.  
The best-performing model per target is automatically selected and saved.

---

## 🎯 Features

### 1️⃣ Vehicle Issue Prediction
- User selects vehicle type, symptom, fuel level, location, and time of day
- ML model predicts the most likely issue (e.g., Dead Battery, Flat Tire, Overheating)

### 2️⃣ Emergency Level Detection
- Classifies situation as:
  - 🟢 **Normal Assistance** — low urgency
  - 🟡 **Urgent Assistance** — needs prompt attention
  - 🔴 **Emergency Tow Required** — immediate danger

### 3️⃣ Service Recommendation
- Recommends the right service type (Fuel Delivery, Mechanic, Tow, etc.)
- Shows 2 nearby dummy providers with ETA, rating, and phone number
- Mock map using Streamlit's built-in map component

### 4️⃣ Model Insights Tab
- Accuracy bar charts
- Severity & symptom distribution from training data
- Emergency level breakdown by location
- Raw dataset preview

---

## 🗃️ Dataset Features

| Feature | Type | Values |
|---|---|---|
| vehicle_type | Categorical | Car, Bike, Truck |
| symptom | Categorical | 8 symptom types |
| fuel_level | Numeric | 0–100 % |
| location_type | Categorical | City, Highway, Rural |
| time_of_day | Categorical | Morning, Afternoon, Evening, Night |

**Targets:**
- `issue` — specific vehicle problem
- `severity` — Low / Medium / High
- `emergency_level` — Normal / Urgent / Emergency Tow Required

---

## 🚀 Future Enhancements
- Google Maps API integration for real nearby providers
- User login & history tracking
- Push notifications for high-severity cases
- Mobile app (React Native / Flutter)
- Real-time IoT data from OBD-II vehicle sensors

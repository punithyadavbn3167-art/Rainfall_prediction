# AI/ML-Based Integrated Heavy Rainfall Early Warning and Inundation Prediction System

**Smart India Hackathon (SIH) MVP — College-Level Prototype**  
**Team Members:** P Manoj Kumar, Raghu Raman, Punith Yadav

---

## 1. Problem Statement
Heavy rainfall events frequently lead to rapid urban waterlogging and inundation, severely disrupting transportation corridors, municipal infrastructure, and citizen safety. Existing systems provide broad regional forecasts from national agencies but lack **hyperlocal, terrain-aware inundation assessments** that combine atmospheric weather with elevation, slope, and historical drainage vulnerabilities.

---

## 2. Solution Overview
This college-level MVP implements an integrated **2-Stage Machine Learning Pipeline**:
1. **Model 1 (Rainfall Prediction)**: Uses atmospheric features (temperature, relative humidity, barometric pressure, wind speed, and cloud cover) to predict expected 24-hour rainfall ($mm$) and classify the probability of **Heavy Rainfall** ($\ge 64.5\text{ mm}$ India Meteorological Department threshold).
2. **Model 2 (Flood Inundation Risk Classification)**: Combines predicted rainfall with local topography (elevation, slope, and historical flooding history) to classify inundation risk into **Low**, **Moderate**, and **High**.
3. **Interactive Dashboard & GIS Risk Map**: Streamlit-based web application with an interactive Folium map showing color-coded urban monitoring stations (🔴 High, 🟡 Moderate, 🟢 Low), live metrics, civic early warning advisories, and SQLite prediction history.

---

## 3. System Architecture

```text
[ Atmospheric Weather Features ]
(Temp, Humidity, Pressure, Wind, Clouds)
             │
             ▼
┌──────────────────────────────────────────────┐
│  Stage 1: Rainfall Prediction (Random Forest)│
│  • Predicted 24h Rainfall (mm)               │
│  • Heavy Rain Probability (≥ 64.5mm)         │
└──────────────────────┬───────────────────────┘
                       │
                       ▼  + [ Local Topography: Elevation, Slope, Historical Flood ]
┌──────────────────────────────────────────────┐
│  Stage 2: Flood Inundation (Random Forest)   │
│  • Multi-class: Low / Moderate / High Risk   │
│  • Hydrological Feature Importance (Gini)    │
└──────────────────────┬───────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────┐
│  Presentation & Storage Layer                │
│  • Streamlit Web UI + Folium GIS Map         │
│  • Automated Civic Early Warning Advisories  │
│  • SQLite Prediction Audit Trail (db)        │
└──────────────────────────────────────────────┘
```

---

## 4. Technology Stack
- **Language**: Python 3.10+
- **Machine Learning**: Scikit-Learn (Random Forest Regressor & Classifier)
- **Data Handling**: Pandas, NumPy
- **Interactive UI**: Streamlit
- **Geospatial Mapping**: Folium, Streamlit-Folium
- **Database**: SQLite3 (`predictions.db`)
- **Model Serialization**: Joblib

---

## 5. Dataset & Hydrological Principles
1. **Atmospheric Dataset (`data/weather_rainfall_data.csv`)**: 1,500 daily records simulating monsoon atmospheric patterns with physical correlations between low barometric pressure, high humidity, cloud cover, and rainfall depth.
2. **Topographical Flood Risk Dataset (`data/flood_risk_data.csv`)**: 1,500 samples across 12 urban stations (e.g., Silk Board, Bellandur, Hebbal, Indiranagar) incorporating elevation, slope gradient, and historical drainage bottlenecks.
3. *Academic Note*: In India, granular street-level automated waterlogging sensor feeds are rarely published as open data. Risk targets are synthesized using a **physics-grounded rational runoff index** (combining precipitation runoff volume, elevation basin pooling, and slope discharge resistance) for college MVP demonstration without misrepresenting synthetic labels as physical sensor measurements.

---

## 6. Model Evaluation Results

### Model 1: Rainfall Prediction
- **Rainfall Quantity Regressor (Random Forest)**:
  - Mean Absolute Error (MAE): **5.34 mm**
  - Root Mean Squared Error (RMSE): **8.34 mm**
  - $R^2$ Score: **0.878**
- **Heavy Rainfall Classifier (IMD $\ge 64.5\text{ mm}$)**:
  - Accuracy: **98.00%**
  - Precision: **85.71%** | Recall: **85.71%** | F1-Score: **85.71%**
  - ROC-AUC: **99.62%**

### Model 2: Flood Inundation Risk Classifier
- **Overall Accuracy**: **93.67%**
- **Macro Precision**: **92.40%** | **Macro Recall**: **93.90%** | **Macro F1-Score**: **93.08%**
- **Confusion Matrix (Test Set, $N=300$)**:
  - High Risk: 48 Correct / 3 Misclassified
  - Low Risk: 90 Correct / 5 Misclassified
  - Moderate Risk: 143 Correct / 11 Misclassified
- **Hydrological Feature Importance**:
  1. `Rainfall_mm`: **54.31%** (Primary runoff driver)
  2. `Slope_deg`: **15.61%** (Flat terrain retains water)
  3. `Elevation_m`: **12.26%** (Low basins collect drainage)
  4. `Historical_Flood`: **11.92%** (Known structural bottlenecks)
  5. `Humidity_pct`: **3.29%**
  6. `Temperature_C`: **2.61%**

---

## 7. Project Structure
```text
rainfall_inundation_system/
│
├── data/
│   ├── flood_risk_data.csv          # Topographical flood dataset
│   ├── generate_datasets.py         # Physics-grounded dataset generator
│   ├── predictions.db               # SQLite database: logs every prediction
│   └── weather_rainfall_data.csv    # Atmospheric weather dataset
│
├── models/
│   ├── rainfall_model.pkl           # Trained Rainfall Model Bundle
│   ├── flood_model.pkl              # Trained Flood Risk Model Bundle
│   └── preprocessors.pkl            # Scalers and label encoders
│
├── src/
│   ├── __init__.py
│   ├── config.py                    # Scalable config, station registry & paths
│   ├── database.py                  # SQLite CRUD helper
│   ├── utils.py                     # Logging, metrics & civic advisory engine
│   ├── preprocessing.py             # Feature scaling & train/test split
│   ├── rainfall_model.py            # Model 1 training script
│   ├── flood_model.py               # Model 2 training script
│   └── prediction.py                # Unified 2-stage inference pipeline
│
├── app.py                           # Interactive Streamlit Web Dashboard
├── requirements.txt                 # Dependencies
└── README.md                        # Project documentation
```

---

## 8. Setup & Execution Instructions (Windows 11)

### 1. Open Terminal in Project Directory
```powershell
cd C:\Users\punith\Downloads\rainfall_inundation_system
```

### 2. Install Dependencies
```powershell
python -m pip install -r requirements.txt
```

### 3. Generate Datasets (Optional, already provided)
```powershell
python data\generate_datasets.py
```

### 4. Train & Validate Models
```powershell
python -m src.rainfall_model
python -m src.flood_model
```

### 5. Launch the Interactive Dashboard
```powershell
streamlit run app.py
```
*The dashboard will automatically open in your default browser at `http://localhost:8501`.*

---

## 9. Viva / Hackathon Demonstration Guide

When presenting to judges:
1. **Show the Problem**: Open the presentation slide highlighting why general state-level alerts fail for localized urban waterlogging (e.g., Silk Board vs Sadashivanagar).
2. **Demonstrate Model 1**: Select the preset **"⛈️ Monsoon Depression (High Risk)"** in the sidebar. Point out how the low pressure ($996\text{ hPa}$) and high humidity ($95\%$) trigger the ML regressor to predict heavy rain.
3. **Demonstrate Model 2 on Map**: Click on **Tab 1: Interactive GIS Inundation Map**. Show how low-elevation valley stations (e.g., Silk Board Junction, Bellandur Lake Catchment) light up as **RED (High Risk)**, whereas higher ridge locations (e.g., Sadashivanagar) remain **GREEN (Low Risk)** under the same storm.
4. **Show Model Explainability**: Open **Tab 2** to prove the model is evaluated with Precision, Recall, and Confusion Matrix, and demonstrate that `Rainfall_mm` and `Slope_deg` dominate feature importance.
5. **Show Database Audit Trail**: Open **Tab 3** to show live SQLite logging and click **"Download CSV Log"**.

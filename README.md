# 🔥 AI-Based Predictive Maintenance and Fouling Prediction System  
### for Shell-and-Tube Heat Exchangers

> **B.Tech Final Year Project** · Chemical Engineering · Machine Learning  
> Built with Python · Streamlit · Scikit-learn · XGBoost · SHAP · Plotly

---

## 📌 Project Overview

This project implements a full-stack, production-quality AI system for predicting fouling behaviour and maintenance requirements in shell-and-tube heat exchangers (STHE). Using a dataset of **10,000 ASPEN-simulated operating points**, seven machine learning models are trained, evaluated, and compared to select the best predictor for the **Fouling Factor Rf** (m²·K/W).

---

## 🎯 Key Capabilities

| Feature | Description |
|---------|-------------|
| **Fouling Factor Prediction** | Predicts Rf from 15 operating parameters |
| **Equipment Health % Estimation** | Real-time health score (0–100%) |
| **Severity Classification** | Low / Medium / High / Critical |
| **Maintenance Recommendation** | Automated action guidance |
| **Remaining Useful Life** | Days before maintenance required |
| **Batch Processing** | Upload CSV, predict all rows, download results |
| **SHAP Explainability** | Feature impact analysis |
| **PDF / CSV Reports** | Downloadable reports |

---

## 📁 Project Structure

```
HeatExchangerAI/
├── data/
│   └── dataset.csv              ← ASPEN HYSYS simulation data (10,000 rows)
├── models/
│   ├── trained_model.pkl        ← Best ML model (auto-selected by R²)
│   ├── scaler.pkl               ← StandardScaler for feature normalisation
│   ├── feature_names.pkl        ← Feature column list
│   └── results.json             ← Per-model evaluation metrics
├── notebooks/
│   └── EDA.ipynb                ← Jupyter notebook for EDA
├── outputs/
│   └── figures/                 ← Saved EDA & evaluation plots
├── src/
│   ├── utils.py                 ← Shared utilities, constants, business logic
│   ├── data_loader.py           ← Dataset loading, validation, summary stats
│   ├── preprocessing.py         ← Cleaning, feature engineering, scaling, split
│   ├── train_model.py           ← 7-model training, CV, metrics, auto-selection
│   ├── evaluate.py              ← Residual plots, feature importance, SHAP
│   └── predict.py               ← Inference engine (single & batch)
├── app.py                       ← Streamlit dashboard (8 pages)
├── requirements.txt             ← Python dependencies
└── README.md                    ← This file
```

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.9 or later
- pip package manager

### Step 1 — Clone / Navigate to project

```bash
cd HeatExchangerAI
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Run the dashboard

```bash
streamlit run app.py
```

The app will open automatically at `http://localhost:8501`

---

## 🤖 Machine Learning Models

| Model | Type | Notes |
|-------|------|-------|
| Linear Regression | Linear | Baseline |
| Decision Tree | Tree | Depth-12 |
| Random Forest | Ensemble | 200 trees, parallel |
| Gradient Boosting | Boosting | 200 estimators, lr=0.05 |
| XGBoost | Boosting | 300 estimators, subsample=0.8 |
| SVR | Kernel Method | RBF kernel, C=10 |
| Extra Trees | Ensemble | 200 trees, parallel |

**Selection criterion:** Highest R² on the held-out test set (80/20 split, random_state=42).

---

## 📊 Evaluation Metrics

- **R² Score** — Coefficient of determination
- **RMSE** — Root Mean Squared Error
- **MAE** — Mean Absolute Error
- **MSE** — Mean Squared Error
- **5-Fold Cross-Validation R²** — Generalisation estimate

---

## 🧮 Feature Engineering

In addition to the 15 raw input features, 6 engineered features are created:

| Feature | Formula |
|---------|---------|
| `Temp_Difference_C` | Hot inlet − Cold inlet |
| `Mass_Flow_Ratio` | Hot flow / Cold flow |
| `Pressure_Drop_Total_bar` | ΔP_Hot + ΔP_Cold |
| `Area_Fouling_Ratio` | Dirty Area / Clean Area |
| `NTU` | Heat Duty × 1000 / (U × Area × LMTD) |
| `Thermal_Efficiency_Index` | Effectiveness × (1 − max(Area_Ratio − 1, 0)) |

---

## 📲 Dashboard Pages

| Page | Description |
|------|-------------|
| 🏠 **Home** | Hero banner, workflow overview, quick-start guide |
| 📊 **Dataset Overview** | Shape, types, missing values, distributions |
| 📈 **EDA** | Histograms, boxplots, correlation heatmap, scatter plots |
| 🤖 **Train Model** | Train all 7 models with live progress, view results |
| 🔮 **Prediction** | Enter parameters → full health assessment + PDF report |
| 📦 **Batch Prediction** | Upload CSV → batch predict → download results |
| 📉 **Model Performance** | Comparison table, radar chart, SHAP, permutation importance |
| ℹ️ **About** | Project info, structure, installation guide |

---

## 📤 Input Parameters

| Parameter | Unit | Range |
|-----------|------|-------|
| Hot Inlet Temperature | °C | 180–220 |
| Cold Inlet Temperature | °C | 30–50 |
| Hot Mass Flow | kg/hr | 8,000–12,000 |
| Cold Mass Flow | kg/hr | 8,000–12,000 |
| Hot Pressure | bar | 4.8–5.2 |
| Cold Pressure | bar | 4.8–5.2 |
| Heat Duty | kW | 350–550 |
| Overall U | W/m²·K | 25–45 |
| LMTD | °C | 85–115 |
| FMTD | °C | 78–110 |
| ΔP Hot | bar | 0.006–0.017 |
| ΔP Cold | bar | 0.025–0.080 |
| Clean Area | m² | ~146.828 |
| Dirty Area | m² | 146–153 |
| HX Effectiveness | — | 0.68–0.90 |

---

## 📤 Output Parameters

| Output | Unit | Description |
|--------|------|-------------|
| `Fouling_Factor_Rf` | m²·K/W | Predicted fouling resistance |
| `Equipment_Health_percent` | % | Overall equipment health |
| `Fouling_Severity` | — | Low / Medium / High / Critical |
| `Maintenance_Status` | — | Healthy / Monitor / Schedule / Immediate |
| `Cleaning_Recommendation` | — | No Action / Inspect / Plan / Immediate |
| `Remaining_Useful_Life_days` | days | Estimated days before maintenance |

---

## 🔬 Severity Thresholds

| Severity | Rf Range (m²·K/W) |
|----------|-------------------|
| Low | Rf < 0.0005 |
| Medium | 0.0005 ≤ Rf < 0.0009 |
| High | 0.0009 ≤ Rf < 0.0013 |
| Critical | Rf ≥ 0.0013 |

---

## 🛠️ Technology Stack

- **Python 3.9+**
- **Streamlit** — Interactive web UI
- **Scikit-learn** — ML models, preprocessing, evaluation
- **XGBoost** — Gradient-boosted trees
- **SHAP** — Model explainability
- **Plotly** — Interactive charts
- **Matplotlib / Seaborn** — Static plots
- **Pandas / NumPy** — Data manipulation
- **Joblib** — Model serialisation
- **FPDF2** — PDF report generation

---

## 📄 License

This project is developed for academic purposes as part of a B.Tech Final Year Project in Chemical Engineering.

---

*Built with ❤️ using Python, Streamlit, and Machine Learning*

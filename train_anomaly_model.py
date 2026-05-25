import pandas as pd
import joblib
import os

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# ---------- LOAD DATA ----------
df = pd.read_csv("data/processed_dataset.csv")

# ---------- FEATURES FOR ANOMALY DETECTION ----------
features = [
    "CPU",
    "Memory",
    "Network",
    "Active_Users",
    "Error_Rate",
    "Pods",
    "Latency"
]

X = df[features]

# ---------- SCALE DATA ----------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------- TRAIN ANOMALY MODEL ----------
model = IsolationForest(
    n_estimators=100,
    contamination=0.05,
    random_state=42
)

model.fit(X_scaled)

# ---------- SAVE MODEL ----------
os.makedirs("backend/models", exist_ok=True)

joblib.dump(model, "backend/models/anomaly_model.pkl")
joblib.dump(scaler, "backend/models/anomaly_scaler.pkl")

print("Anomaly detection model saved successfully.")
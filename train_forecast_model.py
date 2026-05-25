import pandas as pd
from prophet import Prophet
import joblib
import os

# load dataset
df = pd.read_csv("data/processed_dataset.csv")

# prophet requires columns ds and y
cpu_data = df[["Timestamp","CPU"]]

cpu_data = cpu_data.rename(columns={
    "Timestamp":"ds",
    "CPU":"y"
})

# train model
model = Prophet()

model.fit(cpu_data)

# save model
os.makedirs("backend/models",exist_ok=True)

joblib.dump(model,"backend/models/cpu_forecast_model.pkl")

print("CPU forecast model saved")
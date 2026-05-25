import pandas as pd
import numpy as np
import os
import joblib

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# ---------- LOAD DATA ----------
df = pd.read_csv("data/processed_dataset.csv")

# ---------- FEATURES ----------
features = [
    "CPU",
    "Memory",
    "Throughput",
    "Waiting_Time",
    "Active_Users",
    "Network",
    "Job_Priority",
    "Resource_Allocation_Type",
    "Error_Rate",
    "Pods"
]

X = df[features]

# ---------- TARGETS ----------
y_latency = df["Latency"]
y_cost = df["Cost"]

# ---------- SCALE DATA ----------
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# ---------- CREATE SEQUENCES ----------
def create_sequences(X, y, time_steps=5):
    Xs, ys = [], []

    for i in range(len(X) - time_steps):
        Xs.append(X[i:(i + time_steps)])
        ys.append(y[i + time_steps])

    return np.array(Xs), np.array(ys)


time_steps = 5

X_seq, y_latency_seq = create_sequences(X_scaled, y_latency.values, time_steps)
_, y_cost_seq = create_sequences(X_scaled, y_cost.values, time_steps)

# ---------- TRAIN TEST SPLIT ----------
X_train, X_test, y_lat_train, y_lat_test = train_test_split(
    X_seq, y_latency_seq, test_size=0.2, random_state=42
)

_, _, y_cost_train, y_cost_test = train_test_split(
    X_seq, y_cost_seq, test_size=0.2, random_state=42
)

# ---------- LSTM MODEL FOR LATENCY ----------
latency_model = Sequential()

latency_model.add(LSTM(64, input_shape=(time_steps, len(features))))
latency_model.add(Dense(32, activation='relu'))
latency_model.add(Dense(1))

latency_model.compile(
    optimizer='adam',
    loss='mse'
)

latency_model.fit(
    X_train,
    y_lat_train,
    epochs=10,
    batch_size=32,
    validation_data=(X_test, y_lat_test)
)

# ---------- LSTM MODEL FOR COST ----------
cost_model = Sequential()

cost_model.add(LSTM(64, input_shape=(time_steps, len(features))))
cost_model.add(Dense(32, activation='relu'))
cost_model.add(Dense(1))

cost_model.compile(
    optimizer='adam',
    loss='mse'
)

cost_model.fit(
    X_train,
    y_cost_train,
    epochs=10,
    batch_size=32,
    validation_data=(X_test, y_cost_test)
)

# ---------- SAVE MODELS ----------
os.makedirs("backend/models", exist_ok=True)

latency_model.save("backend/models/latency_lstm_model.h5")
cost_model.save("backend/models/cost_lstm_model.h5")

joblib.dump(scaler, "backend/models/scaler.pkl")

print("LSTM models saved successfully.")
import joblib
import pandas as pd

# ---------- LOAD MODELS ----------
latency_model = joblib.load("backend/models/latency_model.pkl")
cost_model = joblib.load("backend/models/cost_model.pkl")

anomaly_model = joblib.load("backend/models/anomaly_model.pkl")
anomaly_scaler = joblib.load("backend/models/anomaly_scaler.pkl")

forecast_model = joblib.load("backend/models/cpu_forecast_model.pkl")

# ---------- FEATURES USED FOR COST & LATENCY ----------
prediction_features = [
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

# ---------- FEATURES USED FOR ANOMALY MODEL ----------
anomaly_features = [
    "CPU",
    "Memory",
    "Network",
    "Active_Users",
    "Error_Rate",
    "Pods",
    "Latency"
]

# ---------- ROOT CAUSE ANALYSIS ----------
def analyze_root_cause(data):

    reasons = []

    if data["Active_Users"] > 300:
        reasons.append("High user traffic")

    if data["Throughput"] > 7:
        reasons.append("Heavy workload processing")

    if data["Error_Rate"] > 5:
        reasons.append("System error spike")

    if data["CPU"] > 85:
        reasons.append("CPU overload")

    if data["Pods"] > 6:
        reasons.append("Unexpected pod scaling")

    if len(reasons) == 0:
        return "Unknown cause"

    return ", ".join(reasons)


# ---------- AUTO HEALING (SIMULATION) ----------
def auto_heal(data):

    updated_data = data.copy()

    # CPU overload healing
    if data["CPU"] > 90:

        updated_data["Pods"] = data["Pods"] + 2
        updated_data["CPU"] = max(50, data["CPU"] - 30)

        return {
            "Action": "Pods increased to reduce CPU load",
            "New_CPU": updated_data["CPU"],
            "New_Pods": updated_data["Pods"],
            "Status": "System stabilized"
        }

    # Too many pods healing
    elif data["Pods"] > 6:

        updated_data["Pods"] = 4

        return {
            "Action": "Reduced unnecessary pods",
            "New_Pods": updated_data["Pods"],
            "Status": "System stabilized"
        }

    # Error spike healing
    elif data["Error_Rate"] > 5:

        return {
            "Action": "Restarting affected service",
            "Status": "Service recovery initiated"
        }

    return {
        "Action": "No healing required",
        "Status": "System normal"
    }


# ---------- FUTURE CPU PREDICTION ----------
def predict_future_cpu():

    future = forecast_model.make_future_dataframe(periods=10, freq="min")

    forecast = forecast_model.predict(future)

    predicted_cpu = forecast["yhat"].iloc[-1]

    return round(predicted_cpu, 2)


# ---------- MAIN PREDICTION FUNCTION ----------
def predict_from_user_input(user_input_dict):

    df = pd.DataFrame([user_input_dict])

    # ---------- COST & LATENCY ----------
    df_pred = df[prediction_features]

    predicted_latency = latency_model.predict(df_pred)[0]
    predicted_cost = cost_model.predict(df_pred)[0]

    # ---------- ANOMALY DETECTION ----------
    df_anomaly = df[anomaly_features]

    scaled_data = anomaly_scaler.transform(df_anomaly)

    anomaly_prediction = anomaly_model.predict(scaled_data)[0]

    if anomaly_prediction == -1:

        anomaly_status = "Anomaly detected"

        reason = analyze_root_cause(user_input_dict)

        healing_result = auto_heal(user_input_dict)

    else:

        anomaly_status = "System normal"
        reason = "No abnormal behaviour detected"

        healing_result = {
            "Action": "No action required",
            "Status": "System normal"
        }

    # ---------- FUTURE PREDICTION ----------
    future_cpu = predict_future_cpu()

    if future_cpu > 85:
        future_status = "Warning: High CPU load expected"
    else:
        future_status = "System stable in next 10 minutes"

    return {
        "Predicted_Latency": round(predicted_latency, 2),
        "Predicted_Cost": round(predicted_cost, 2),
        "Anomaly_Status": anomaly_status,
        "Reason": reason,
        "Auto_Healing": healing_result,
        "Predicted_CPU_10_Min": future_cpu,
        "Future_Status": future_status
    }


# ---------- TEST RUN ----------
if __name__ == "__main__":

    sample_input = {
        "CPU": 95,
        "Memory": 5000,
        "Throughput": 8,
        "Waiting_Time": 200,
        "Active_Users": 400,
        "Network": 300,
        "Job_Priority": 2,
        "Resource_Allocation_Type": 1,
        "Error_Rate": 2,
        "Pods": 4,
        "Latency": 250
    }

    result = predict_from_user_input(sample_input)

    print(result)
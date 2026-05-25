import pandas as pd
import numpy as np

# ---------- LOAD DATA ----------

def preprocess_dataset(input_path, output_path):
    df = pd.read_csv(input_path)

    print("Original Shape:", df.shape)

    # ---------- DROP UNWANTED COLUMNS ----------
    columns_to_drop = [
        "Job_ID",
        "Task_Start_Time",
        "Task_End_Time",
        "Scheduler_Type"
    ]

    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])

    # ---------- RENAME COLUMNS FOR CLEANNESS ----------
    df = df.rename(columns={
        "CPU_Utilization (%)": "CPU",
        "Memory_Consumption (MB)": "Memory",
        "Task_Execution_Time (ms)": "Latency",
        "System_Throughput (tasks/sec)": "Throughput",
        "Task_Waiting_Time (ms)": "Waiting_Time",
        "Number_of_Active_Users": "Active_Users",
        "Network_Bandwidth_Utilization (Mbps)": "Network",
        "Error_Rate (%)": "Error_Rate"
    })

    # ---------- ENCODE CATEGORICAL VARIABLES ----------

    # Job Priority Encoding
    priority_map = {"Low": 1, "Medium": 2, "High": 3}
    df["Job_Priority"] = df["Job_Priority"].map(priority_map)

    # Resource Allocation Encoding
    allocation_map = {"Static": 0, "Dynamic": 1}
    df["Resource_Allocation_Type"] = df["Resource_Allocation_Type"].map(allocation_map)

    # Data Source Encoding
    df["Data_Source"] = df["Data_Source"].astype("category").cat.codes

    # ---------- CREATE PODS COLUMN (Simulated Scaling Logic) ----------
    def calculate_pods(throughput):
        if throughput > 8:
            return 8
        elif throughput > 6:
            return 6
        elif throughput > 4:
            return 4
        else:
            return 2

    df["Pods"] = df["Throughput"].apply(calculate_pods)

    # ---------- CREATE COST COLUMN ----------
    df["Cost"] = (
        df["CPU"] * 0.05 +
        df["Memory"] * 0.02 +
        df["Network"] * 0.03 +
        df["Pods"] * 10
    )

    # ---------- ADD TIMESTAMP COLUMN (IMPORTANT FOR ANOMALY + FORECASTING) ----------
    df["Timestamp"] = pd.date_range(
        start="2024-01-01",
        periods=len(df),
        freq="1min"
    )

    # Move timestamp to first column
    cols = ["Timestamp"] + [col for col in df.columns if col != "Timestamp"]
    df = df[cols]

    print("Processed Shape:", df.shape)

    # ---------- SAVE CLEANED DATA ----------
    df.to_csv(output_path, index=False)
    print("Cleaned dataset saved to:", output_path)


# ---------- RUN SCRIPT ----------
if __name__ == "__main__":
    preprocess_dataset(
        input_path=r"D:\cloud_deployment_project\cloud_dataset.csv",
        output_path="data/processed_dataset.csv"
    )
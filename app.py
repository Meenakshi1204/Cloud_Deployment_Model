import streamlit as st
from predict_service import predict_from_user_input

# Page configuration
st.set_page_config(
    page_title="Deployment Prediction System",
    page_icon="🚀",
    layout="wide"
)

# Custom CSS for better UI
st.markdown("""
<style>
.main {
    background-color: #f5f7fa;
}
.stButton>button {
    background-color: #4CAF50;
    color: white;
    font-size: 16px;
    border-radius: 8px;
    padding: 10px 24px;
}
</style>
""", unsafe_allow_html=True)

# Title
st.title("🚀 Deployment Resource Prediction System")
st.markdown("### Enter system parameters to predict deployment outcome")

# Two column layout
col1, col2 = st.columns(2)

with col1:
    CPU = st.number_input("CPU Usage (%)", min_value=0.0)
    Memory = st.number_input("Memory Usage", min_value=0.0)
    Throughput = st.number_input("Throughput", min_value=0.0)
    Waiting_Time = st.number_input("Waiting Time (ms)", min_value=0.0)
    Active_Users = st.number_input("Active Users", min_value=0, step=1)
    Latency = st.number_input("Latency (ms)", min_value=0.0)

with col2:
    Network = st.number_input("Network Usage", min_value=0.0)
    Job_Priority = st.selectbox("Job Priority", [1, 2, 3])
    Resource_Allocation_Type = st.selectbox("Resource Allocation Type", [0, 1])
    Error_Rate = st.number_input("Error Rate (%)", min_value=0.0)
    Pods = st.number_input("Number of Pods", min_value=0, step=1)

st.markdown("---")

# Predict button
if st.button("🔍 Predict Deployment Status"):

    input_data = {
        "CPU": CPU,
        "Memory": Memory,
        "Throughput": Throughput,
        "Waiting_Time": Waiting_Time,
        "Active_Users": Active_Users,
        "Network": Network,
        "Job_Priority": Job_Priority,
        "Resource_Allocation_Type": Resource_Allocation_Type,
        "Error_Rate": Error_Rate,
        "Pods": Pods,
        "Latency": Latency
    }

    result = predict_from_user_input(input_data)

    st.success("Prediction Completed ✅")

    st.subheader("📊 Prediction Result")

    st.write("Predicted Latency:", result["Predicted_Latency"])
    st.write("Predicted Cost:", result["Predicted_Cost"])

    st.write("Anomaly Status:", result["Anomaly_Status"])
    st.write("Reason:", result["Reason"])
    st.write("Auto Healing:", result["Auto_Healing"])

    st.write("Predicted CPU After 10 Minutes:", result["Predicted_CPU_10_Min"])
    st.write("Future Status:", result["Future_Status"])
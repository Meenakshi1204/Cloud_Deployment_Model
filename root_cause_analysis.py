def analyze_root_cause(data):

    reasons = []

    if data["Active_Users"] > 200:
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
        return "Unknown anomaly cause"

    return ", ".join(reasons)
import pandas as pd
from config import AI_SUCCESS, CHANNEL_CAPACITY, CHANNELS
from src.optimization import optimize_allocation, allocation_cost, monte_carlo


def run_sensitivity_analysis(demand, success_levels=(0.5, 0.7, 0.9), ai_capacities=(400, 500, 600)):
    """Compare optimized decisions under alternative AI-success and capacity assumptions."""
    rows = []
    for success in success_levels:
        probabilities = {category: float(success) for category in AI_SUCCESS}
        for ai_capacity in ai_capacities:
            capacities = dict(CHANNEL_CAPACITY)
            capacities["AI"] = int(ai_capacity)
            allocation, objective = optimize_allocation(
                demand, ai_success=probabilities, capacities=capacities
            )
            loads = allocation[CHANNELS].sum()
            rows.append({
                "ai_success_scenario": success,
                "ai_capacity": ai_capacity,
                "objective_cost": objective,
                "ai_load": int(loads["AI"]),
                "l1_load": int(loads["L1"]),
                "expert_load": int(loads["Expert"]),
                "ai_utilization": float(loads["AI"] / ai_capacity),
                "l1_utilization": float(loads["L1"] / capacities["L1"]),
                "expert_utilization": float(loads["Expert"] / capacities["Expert"]),
            })
    return pd.DataFrame(rows)

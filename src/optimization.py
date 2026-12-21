import numpy as np
import pandas as pd
from scipy.optimize import minimize

from config import (
    AI_SUCCESS, CHANNEL_COST, ESCALATION_COST, CHANNEL_CAPACITY,
    CHANNELS, LOAD_COST_QUADRATIC, OVERLOAD_PENALTY,
)


def demand_by_category(df):
    counts = df["category"].value_counts()
    return {k: int(counts.get(k, 0)) for k in AI_SUCCESS}


def expected_unit_cost(category, channel, ai_success=None):
    """Expected direct cost per ticket, including AI failure escalation to L1."""
    probs = AI_SUCCESS if ai_success is None else ai_success
    if channel == "AI":
        p = float(probs.get(category, 0.5))
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"AI success probability for {category} must be in [0, 1].")
        return CHANNEL_COST["AI"] + (1.0 - p) * (
            CHANNEL_COST["L1"] + ESCALATION_COST
        )
    return CHANNEL_COST[channel]


def allocation_cost(allocation, ai_success=None):
    """Deterministic objective shared by the optimizer and reporting/tests."""
    total = 0.0
    loads = allocation[CHANNELS].sum(axis=0).to_numpy(dtype=float)
    for category in allocation.index:
        for channel in CHANNELS:
            total += float(allocation.loc[category, channel]) * expected_unit_cost(
                category, channel, ai_success
            )
    congestion = sum(
        LOAD_COST_QUADRATIC[channel] * loads[j] ** 2
        for j, channel in enumerate(CHANNELS)
    )
    return float(total + congestion)


def optimize_allocation(demand, ai_success=None, capacities=None):
    probs = AI_SUCCESS if ai_success is None else ai_success
    caps_dict = CHANNEL_CAPACITY if capacities is None else capacities
    cats = list(demand)
    d = np.array([demand[k] for k in cats], dtype=float)
    cap = np.array([caps_dict[c] for c in CHANNELS], dtype=float)
    if np.any(d < 0):
        raise ValueError("Demand cannot be negative.")
    if d.sum() > cap.sum():
        raise ValueError("Total demand exceeds total modeled capacity; increase capacity or reduce demand.")

    nk, nj = len(cats), len(CHANNELS)
    linear = np.zeros((nk, nj))
    for i, category in enumerate(cats):
        linear[i] = [expected_unit_cost(category, c, probs) for c in CHANNELS]
    q = np.array([LOAD_COST_QUADRATIC[c] for c in CHANNELS], dtype=float)

    def objective(z):
        x = z.reshape(nk, nj)
        loads = x.sum(axis=0)
        return float((linear * x).sum() + (q * loads**2).sum())

    constraints = [
        {"type": "eq", "fun": lambda z, i=i: z.reshape(nk, nj)[i].sum() - d[i]}
        for i in range(nk)
    ]
    constraints += [
        {"type": "ineq", "fun": lambda z, j=j: cap[j] - z.reshape(nk, nj)[:, j].sum()}
        for j in range(nj)
    ]
    x0 = np.zeros((nk, nj))
    for i in range(nk):
        x0[i] = d[i] * cap / cap.sum()
    res = minimize(
        objective, x0.ravel(), method="SLSQP",
        bounds=[(0, None)] * (nk * nj), constraints=constraints,
        options={"maxiter": 1500, "ftol": 1e-9},
    )
    if not res.success:
        raise RuntimeError(f"Optimization did not converge: {res.message}")

    continuous = res.x.reshape(nk, nj)
    integer = np.floor(continuous + 1e-9).astype(int)
    # Restore each category's exact demand, preferring its largest fractional parts.
    for i in range(nk):
        remainder = int(round(d[i] - integer[i].sum()))
        order = np.argsort(-(continuous[i] - integer[i]))
        for j in order[:remainder]:
            integer[i, j] += 1

    # Repair any capacity excess introduced by integer rounding.
    for j in range(nj):
        while integer[:, j].sum() > cap[j]:
            candidates = [
                (i, jj) for i in range(nk) for jj in range(nj)
                if jj != j and integer[i, j] > 0 and integer[:, jj].sum() < cap[jj]
            ]
            if not candidates:
                raise RuntimeError("Integer rounding made capacities infeasible.")
            i, jj = min(
                candidates,
                key=lambda pair: linear[pair[0], pair[1]] - linear[pair[0], j],
            )
            integer[i, j] -= 1
            integer[i, jj] += 1

    result = pd.DataFrame(integer, index=cats, columns=CHANNELS)
    # Return the objective of the actual integer allocation, not the pre-rounded point.
    return result, allocation_cost(result, probs)


def baseline_allocation(demand):
    ai_categories = {"ACCOUNT", "DELIVERY", "INVOICE", "SUBSCRIPTION", "SHIPPING"}
    expert_categories = {"CONTACT", "FEEDBACK", "REFUND"}
    rows = {}
    for category, n in demand.items():
        row = {c: 0 for c in CHANNELS}
        if category in ai_categories:
            row["AI"] = n
        elif category in expert_categories:
            row["Expert"] = n
        else:
            row["L1"] = n
        rows[category] = row
    return pd.DataFrame.from_dict(rows, orient="index").reindex(columns=CHANNELS, fill_value=0)


def monte_carlo(allocation, n_sims=500, seed=42, ai_success=None, capacities=None):
    probs = AI_SUCCESS if ai_success is None else ai_success
    caps_dict = CHANNEL_CAPACITY if capacities is None else capacities
    rng = np.random.default_rng(seed)
    cats = list(allocation.index)
    capacities_array = np.array([caps_dict[c] for c in CHANNELS], dtype=float)
    results = []

    for _ in range(n_sims):
        total_cost = 0.0
        escalations = 0
        total = 0
        loads = np.zeros(len(CHANNELS))
        for category in cats:
            planned = allocation.loc[category, CHANNELS].to_numpy(dtype=int)
            planned_total = int(planned.sum())
            actual = int(rng.poisson(max(0, planned_total)))
            total += actual
            if planned_total == 0:
                continue
            routed = rng.multinomial(actual, planned / planned_total)
            ai_n, l1_n, expert_n = map(int, routed)
            p = float(probs.get(category, 0.5))
            if not 0.0 <= p <= 1.0:
                raise ValueError(f"AI success probability for {category} must be in [0, 1].")
            failed = ai_n - int(rng.binomial(ai_n, p))
            escalations += failed
            loads += [ai_n, l1_n + failed, expert_n]

            # Same direct unit-cost logic as expected_unit_cost/allocation_cost.
            total_cost += ai_n * CHANNEL_COST["AI"]
            total_cost += (l1_n + failed) * CHANNEL_COST["L1"]
            total_cost += expert_n * CHANNEL_COST["Expert"]
            total_cost += failed * ESCALATION_COST

        utilization = loads / capacities_array
        overload = np.maximum(loads - capacities_array, 0)
        congestion_cost = sum(
            LOAD_COST_QUADRATIC[channel] * loads[j] ** 2
            for j, channel in enumerate(CHANNELS)
        )
        overload_cost = OVERLOAD_PENALTY * float(np.sum(overload**2))
        total_cost += congestion_cost + overload_cost
        waiting_proxy = float(np.sum(5 * utilization**2 + 20 * (utilization > 1) * (utilization - 1)))
        results.append({
            "cost": total_cost,
            "direct_and_congestion_cost": total_cost - overload_cost,
            "overload_penalty": overload_cost,
            "waiting_proxy": waiting_proxy,
            "escalation_rate": escalations / max(total, 1),
            "capacity_violation": int(overload.sum()),
            "total_tickets": total,
        })
    return pd.DataFrame(results)

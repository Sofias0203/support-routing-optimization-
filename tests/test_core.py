import unittest
import pandas as pd

from config import CHANNEL_CAPACITY, CHANNELS
from src.optimization import (
    optimize_allocation, monte_carlo, allocation_cost, expected_unit_cost,
)
from src.sensitivity_analysis import run_sensitivity_analysis


class OptimizationTests(unittest.TestCase):
    def setUp(self):
        self.demand = {
            "ACCOUNT": 20, "CANCEL": 10, "CONTACT": 8, "DELIVERY": 25,
            "FEEDBACK": 8, "INVOICE": 20, "SUBSCRIPTION": 15,
            "ORDER": 25, "PAYMENT": 20, "REFUND": 15, "SHIPPING": 14,
        }

    def test_allocation_preserves_demand_and_capacity(self):
        allocation, objective = optimize_allocation(self.demand)
        self.assertEqual(allocation.sum(axis=1).to_dict(), self.demand)
        self.assertTrue((allocation.to_numpy() >= 0).all())
        for channel in CHANNELS:
            self.assertLessEqual(allocation[channel].sum(), CHANNEL_CAPACITY[channel])
        self.assertAlmostEqual(objective, allocation_cost(allocation), places=7)

    def test_ai_failure_cost_includes_l1_and_escalation(self):
        expected = 0.20 + (1 - 0.5) * (1.50 + 2.40)
        self.assertAlmostEqual(expected_unit_cost("TEST", "AI", {"TEST": 0.5}), expected)

    def test_invalid_probability_is_rejected(self):
        with self.assertRaises(ValueError):
            optimize_allocation(self.demand, ai_success={k: 1.2 for k in self.demand})

    def test_monte_carlo_output_and_reproducibility(self):
        allocation, _ = optimize_allocation(self.demand)
        first = monte_carlo(allocation, n_sims=12, seed=7)
        second = monte_carlo(allocation, n_sims=12, seed=7)
        self.assertEqual(len(first), 12)
        self.assertTrue({
            "cost", "waiting_proxy", "escalation_rate", "capacity_violation",
            "overload_penalty", "direct_and_congestion_cost",
        }.issubset(first.columns))
        pd.testing.assert_frame_equal(first, second)
        self.assertTrue((first["cost"] >= 0).all())

    def test_sensitivity_analysis_returns_all_scenarios(self):
        result = run_sensitivity_analysis(
            self.demand, success_levels=(0.5, 0.9), ai_capacities=(400, 500)
        )
        self.assertEqual(len(result), 4)
        self.assertTrue((result["ai_utilization"] <= 1.0 + 1e-9).all())


if __name__ == "__main__":
    unittest.main()

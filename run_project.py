from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import N_MONTE_CARLO, RANDOM_STATE
from src.data_utils import load_dataset
from src.modeling import train_models
from src.optimization import demand_by_category, optimize_allocation, baseline_allocation, monte_carlo
from src.sensitivity_analysis import run_sensitivity_analysis


def scale_demand_exactly(demand, target_total=700):
    """Scale category counts while keeping the requested total exactly."""
    keys = list(demand)
    values = np.array([demand[k] for k in keys], dtype=float)
    if values.sum() == 0:
        return {k: 0 for k in keys}
    raw = values * min(1.0, target_total / values.sum())
    scaled = np.floor(raw).astype(int)
    remaining = min(target_total, int(values.sum())) - int(scaled.sum())
    order = np.argsort(-(raw - scaled))
    for i in order[:remaining]:
        scaled[i] += 1
    return dict(zip(keys, scaled.tolist()))


def main():
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    df = load_dataset()
    print(f"Загружено обращений: {len(df):,}")
    print("Доля пропусков в данных:")
    columns = [c for c in ["first_response_time", "time_to_resolution", "ticket_status"] if c in df]
    if columns:
        print(df[columns].isna().mean())

    metrics = train_models(df)
    print("ML category accuracy:", round(metrics["category_classifier"]["accuracy"], 4))
    print("ML category macro-F1:", round(metrics["category_classifier"]["macro_f1"], 4))

    demand = scale_demand_exactly(demand_by_category(df), target_total=700)
    optimized, objective = optimize_allocation(demand)
    baseline = baseline_allocation(demand)
    optimized.to_csv(results_dir / "optimized_allocation.csv")
    baseline.to_csv(results_dir / "baseline_allocation.csv")
    print("Оптимизационная целевая функция после целочисленного округления:", round(objective, 3))
    print("Загрузка каналов:")
    print(optimized.sum(axis=0))

    opt_mc = monte_carlo(optimized, n_sims=N_MONTE_CARLO, seed=RANDOM_STATE)
    base_mc = monte_carlo(baseline, n_sims=N_MONTE_CARLO, seed=RANDOM_STATE)
    opt_mc["strategy"] = "Оптимизация"
    base_mc["strategy"] = "Базовая стратегия"
    combined = pd.concat([opt_mc, base_mc], ignore_index=True)
    combined.to_csv(results_dir / "monte_carlo_runs.csv", index=False)
    summary = combined.groupby("strategy").agg(["mean", "std"]).round(3)
    summary.to_csv(results_dir / "monte_carlo_summary.csv")
    print("Итоги имитационного моделирования:\n", summary)

    sensitivity = run_sensitivity_analysis(demand)
    sensitivity.to_csv(results_dir / "sensitivity_analysis.csv", index=False)
    print("Анализ чувствительности сохранён: results/sensitivity_analysis.csv")

    for metric, title, ylabel, filename in [
        ("cost", "Сравнение затрат по стратегиям", "Условные единицы", "cost_comparison.png"),
        ("waiting_proxy", "Сравнение прокси-показателя ожидания", "Условные единицы", "waiting_comparison.png"),
    ]:
        ax = combined.boxplot(column=metric, by="strategy", figsize=(7, 5))
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        plt.suptitle("")
        plt.tight_layout()
        plt.savefig(results_dir / filename, dpi=160)
        plt.close()

    print("Расчёт завершён. Результаты находятся в папке results/.")


if __name__ == "__main__":
    main()


from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from src.data_utils import load_dataset
from src.modeling import train_models
from src.optimization import demand_by_category, optimize_allocation, baseline_allocation, monte_carlo


def main():
    Path("results").mkdir(exist_ok=True)
    df = load_dataset()
    print(f"Загружено обращений: {len(df):,}")
    print("Доля пропусков в данных:")
    print(df[[c for c in ["first_response_time", "time_to_resolution", "ticket_status"] if c in df]].isna().mean())
    train_models(df)
    demand = demand_by_category(df)
    scale = min(1.0, 700 / max(sum(demand.values()), 1))
    demand = {k: max(1, round(v * scale)) for k, v in demand.items()}
    optimized, _ = optimize_allocation(demand)
    baseline = baseline_allocation(demand)
    optimized.to_csv("results/optimized_allocation.csv")
    baseline.to_csv("results/baseline_allocation.csv")
    opt_mc = monte_carlo(optimized, n_sims=500, seed=42)
    base_mc = monte_carlo(baseline, n_sims=500, seed=42)
    opt_mc["strategy"] = "Оптимизация"
    base_mc["strategy"] = "Базовая стратегия"
    combined = pd.concat([opt_mc, base_mc], ignore_index=True)
    combined.to_csv("results/monte_carlo_runs.csv", index=False)
    summary = combined.groupby("strategy").agg(["mean", "std"]).round(3)
    summary.to_csv("results/monte_carlo_summary.csv")
    print("Итоги имитационного моделирования:\n", summary)
    for metric, title, ylabel, filename in [
        ("cost", "Сравнение затрат по стратегиям", "Затраты, условные единицы", "cost_comparison.png"),
        ("waiting_proxy", "Сравнение расчётного ожидания по стратегиям", "Условные единицы", "waiting_comparison.png")]:
        ax = combined.boxplot(column=metric, by="strategy", figsize=(7, 5))
        ax.set_title(title); ax.set_ylabel(ylabel)
        plt.suptitle(""); plt.tight_layout(); plt.savefig(Path("results") / filename, dpi=160); plt.close()
    print("Расчёт завершён. Результаты находятся в папке results/.")

if __name__ == "__main__":
    main()

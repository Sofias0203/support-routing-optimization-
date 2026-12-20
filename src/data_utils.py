from pathlib import Path
import pandas as pd
from config import DATA_URL, DATA_PATH


def load_dataset(path: str = DATA_PATH) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading Bitext customer-support intent dataset...")
        df = pd.read_csv(DATA_URL)
        df.to_csv(p, index=False)
    else:
        df = pd.read_csv(p)
    required = {"instruction", "category", "intent"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df = df.dropna(subset=["instruction", "category", "intent"]).copy()
    df["instruction"] = df["instruction"].astype(str)
    df["category"] = df["category"].astype(str).str.strip().str.upper()
    df["intent"] = df["intent"].astype(str).str.strip().str.lower()
    return df

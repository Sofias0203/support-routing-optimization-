from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report


def _train_classifier(df, target, out_path):
    X_train, X_test, y_train, y_test = train_test_split(
        df["instruction"], df[target], test_size=0.2,
        random_state=42, stratify=df[target],
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=50000,
            stop_words="english", sublinear_tf=True,
        )),
        ("classifier", LogisticRegression(max_iter=1800, class_weight="balanced")),
    ])
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    metrics = {
        "rows": int(len(df)), "classes": int(df[target].nunique()),
        "accuracy": float(accuracy_score(y_test, prediction)),
        "macro_f1": float(f1_score(y_test, prediction, average="macro")),
        "report": classification_report(
            y_test, prediction, output_dict=True, zero_division=0
        ),
    }
    joblib.dump(model, out_path)
    return metrics


def train_models(df: pd.DataFrame, out_dir="results"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    category = _train_classifier(df, "category", out / "category_classifier.joblib")
    intent = _train_classifier(df, "intent", out / "intent_classifier.joblib")
    metrics = {"category_classifier": category, "intent_classifier": intent}
    (out / "ml_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    counts = df["category"].value_counts().sort_values(ascending=False)
    ax = counts.plot(kind="bar", figsize=(10, 5), rot=35)
    ax.set_title("Customer support requests by category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Requests")
    plt.tight_layout()
    plt.savefig(out / "requests_by_category.png", dpi=160)
    plt.close()
    return metrics


def predict_category(text, model_path="results/category_classifier.joblib"):
    """Predict a ticket category using the trained text classifier."""
    model = joblib.load(model_path)
    return str(model.predict([text])[0]).upper()


def route_ticket(text, allocation, model_path="results/category_classifier.joblib", seed=42):
    """Use ML-predicted category and optimized category shares to select a channel."""
    import numpy as np

    category = predict_category(text, model_path)
    if category not in allocation.index:
        raise ValueError(f"Predicted category {category!r} is absent from allocation.")
    shares = allocation.loc[category, ["AI", "L1", "Expert"]].to_numpy(dtype=float)
    if shares.sum() <= 0:
        raise ValueError(f"No routing allocation is available for category {category!r}.")
    probabilities = shares / shares.sum()
    rng = np.random.default_rng(seed)
    channel = str(rng.choice(["AI", "L1", "Expert"], p=probabilities))
    return {"category": category, "channel": channel, "routing_probabilities": dict(zip(["AI", "L1", "Expert"], probabilities.tolist()))}


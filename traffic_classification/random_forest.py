"""Traffic classification with a Random Forest.

Run on built-in synthetic data (demo only):
    python traffic_classification/random_forest.py

Run on your own flow-level CSV (numeric feature columns plus one label column):
    python traffic_classification/random_forest.py --csv flows.csv --label label
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# Typical (mean packet size [bytes], mean inter-arrival time [ms],
# flow duration [s], downlink/uplink byte ratio) per class. Illustrative values.
PROFILES = {
    "web": (600, 120, 8, 6.0),
    "video": (1100, 15, 180, 20.0),
    "voip": (180, 20, 150, 1.1),
    "gaming": (130, 45, 600, 1.8),
    "file_transfer": (1300, 4, 40, 25.0),
}


def make_synthetic_flows(n_per_class: int, seed: int) -> pd.DataFrame:
    """Generate noisy, overlapping flow statistics for each traffic class."""
    rng = np.random.default_rng(seed)
    frames = []
    for label, (size, iat, duration, ratio) in PROFILES.items():

        def noisy(center, sigma=0.6):
            return center * rng.lognormal(0.0, sigma, n_per_class)

        frames.append(
            pd.DataFrame(
                {
                    "mean_packet_size": np.clip(noisy(size, 0.35), 40, 1500),
                    "mean_inter_arrival_ms": noisy(iat),
                    "flow_duration_s": noisy(duration, 0.9),
                    "down_up_ratio": noisy(ratio),
                    "label": label,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def load_csv(path: str, label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if label not in df.columns:
        raise SystemExit(f"Column '{label}' not found. Columns: {list(df.columns)}")
    features = df.drop(columns=label).select_dtypes("number")
    if features.empty:
        raise SystemExit("The CSV has no numeric feature columns.")
    data = features.assign(label=df[label]).replace([np.inf, -np.inf], np.nan)
    return data.dropna()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", help="flow-level CSV file (default: synthetic data)")
    parser.add_argument("--label", default="label", help="label column in the CSV")
    parser.add_argument("--trees", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.csv:
        data = load_csv(args.csv, args.label)
    else:
        print("Using SYNTHETIC data: the scores below do not reflect real traffic.\n")
        data = make_synthetic_flows(n_per_class=1000, seed=args.seed)

    X, y = data.drop(columns="label"), data["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=args.seed
    )

    model = RandomForestClassifier(
        n_estimators=args.trees,
        class_weight="balanced",
        n_jobs=-1,
        random_state=args.seed,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
    print(classification_report(y_test, y_pred, digits=4))
    print("Confusion matrix (rows = true, columns = predicted):")
    matrix = confusion_matrix(y_test, y_pred, labels=model.classes_)
    print(pd.DataFrame(matrix, index=model.classes_, columns=model.classes_))
    print("\nFeature importance:")
    importance = pd.Series(model.feature_importances_, index=X.columns)
    print(importance.sort_values(ascending=False).head(15).round(4).to_string())


if __name__ == "__main__":
    main()

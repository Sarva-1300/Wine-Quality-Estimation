"""Use the saved model on new wines.

  python predict.py                          # demo on one example wine
  python predict.py --csv new_wines.csv --wine-type red
"""
import argparse

import joblib
import pandas as pd

from src.data import ROOT

MODEL_PATH = ROOT / "models" / "wine_quality_model.joblib"
COLUMNS = ["fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar",
           "chlorides", "free_sulfur_dioxide", "total_sulfur_dioxide", "density",
           "pH", "sulphates", "alcohol"]
EXAMPLE = [7.0, 0.30, 0.32, 5.0, 0.045, 30, 130, 0.9940, 3.20, 0.50, 11.0]


def predict(df: pd.DataFrame, wine_type: str):
    df = df.rename(columns=lambda c: c.strip().replace(" ", "_"))
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns: {', '.join(missing)}")
    X = df[COLUMNS].astype(float)
    X["is_red"] = int(wine_type == "red")
    return joblib.load(MODEL_PATH).predict(X)


def main():
    parser = argparse.ArgumentParser(description="Predict wine quality.")
    parser.add_argument("--csv", help="CSV file with the 11 measurements (, or ; separated)")
    parser.add_argument("--wine-type", choices=["red", "white"], default="white")
    args = parser.parse_args()

    if args.csv:
        df = pd.read_csv(args.csv, sep=None, engine="python")
    else:
        df = pd.DataFrame([EXAMPLE], columns=COLUMNS)

    df["predicted_quality"] = predict(df, args.wine_type).round(2)
    if args.csv:
        print(df.to_string(index=False))
    else:
        print(f"Predicted quality of the example {args.wine_type} wine: "
              f"{df.predicted_quality[0]:.2f} / 10")


if __name__ == "__main__":
    main()

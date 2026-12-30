"""Step 1 and 2: data quality checks and exploratory data analysis."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.data import ROOT, TARGET, clean, iqr_outlier_counts, load_raw

FIG = ROOT / "outputs" / "figures"
OUT = ROOT / "outputs"


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=130)
    plt.close()


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    raw = load_raw()
    df = clean(raw)

    print("Raw shape:", raw.shape)
    print("Missing values:", int(raw.isna().sum().sum()))
    print("Duplicate rows:", int(raw.duplicated().sum()))
    print("Clean shape:", df.shape)
    print("Rows per type after cleaning (1 = red):", df.is_red.value_counts().to_dict())
    print("Same measurements, different score:",
          int(df.drop(columns=TARGET).duplicated().sum()))
    print("\nIQR outliers per column:\n", iqr_outlier_counts(df).to_string())

    df.describe().T.to_csv(OUT / "summary_statistics.csv")
    corr = df.corr()
    print("\nCorrelation with quality:\n",
          corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).round(3).to_string())
    print("\nMeans by quality:\n",
          df.groupby(TARGET)[["alcohol", "volatile_acidity", "density", "chlorides"]]
          .mean().round(4).to_string())

    types = df.assign(wine=np.where(df.is_red == 1, "red", "white"))
    palette = {"red": "#8b1e3f", "white": "#d4b158"}

    plt.figure(figsize=(8, 4.5))
    sns.countplot(data=types, x=TARGET, hue="wine", palette=palette)
    plt.title("Distribution of quality scores")
    save("quality_distribution.png")

    features = [c for c in df.columns if c not in (TARGET, "is_red")]
    fig, axes = plt.subplots(3, 4, figsize=(15, 10))
    for ax, col in zip(axes.flat, features):
        sns.histplot(df[col], bins=40, ax=ax, color="#8b1e3f")
    axes.flat[-1].axis("off")
    save("feature_distributions.png")

    fig, axes = plt.subplots(3, 4, figsize=(15, 10))
    for ax, col in zip(axes.flat, features):
        sns.boxplot(data=df, x=TARGET, y=col, ax=ax, color="#d4b158", fliersize=1.5)
    axes.flat[-1].axis("off")
    save("features_vs_quality.png")

    plt.figure(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, annot_kws={"size": 8})
    plt.title("Correlation matrix")
    save("correlation_heatmap.png")


if __name__ == "__main__":
    main()

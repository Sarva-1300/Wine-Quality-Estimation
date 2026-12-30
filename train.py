"""Step 3 to 5: model comparison, tuning, evaluation, feature importance, saving."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
                              HistGradientBoostingRegressor, RandomForestRegressor)
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (KFold, RandomizedSearchCV, cross_validate,
                                     train_test_split)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from src.data import RANDOM_STATE, ROOT, TARGET, clean, load_raw
from src.features import QuantileClipper, WineFeatureEngineer

FIG = ROOT / "outputs" / "figures"
OUT = ROOT / "outputs"
CV = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
SCORING = {"mae": "neg_mean_absolute_error",
           "rmse": "neg_root_mean_squared_error",
           "r2": "r2"}


def pipeline(model, clip=True, engineer=True):
    steps = []
    if clip:
        steps.append(("clip", QuantileClipper()))
    if engineer:
        steps.append(("features", WineFeatureEngineer()))
    steps += [("scale", StandardScaler()), ("model", model)]
    return Pipeline(steps)


def cv_scores(est, X, y):
    r = cross_validate(est, X, y, cv=CV, scoring=SCORING, n_jobs=-1)
    return {"cv_mae": -r["test_mae"].mean(),
            "cv_rmse": -r["test_rmse"].mean(),
            "cv_r2": r["test_r2"].mean()}


def metrics(y, pred):
    return {"mae": float(mean_absolute_error(y, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": float(r2_score(y, pred)),
            "exact_after_rounding": float(np.mean(np.rint(pred) == y)),
            "within_1_point": float(np.mean(np.abs(np.rint(pred) - y) <= 1))}


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=130)
    plt.close()


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    df = clean(load_raw())
    X, y = df.drop(columns=TARGET), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    print(f"Train: {len(X_train)}  Test: {len(X_test)}")

    rs = RANDOM_STATE
    models = {
        "Baseline (mean)": DummyRegressor(),
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.01),
        "K-Nearest Neighbours": KNeighborsRegressor(n_neighbors=25, weights="distance"),
        "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=rs),
        "SVR (RBF)": SVR(C=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=rs),
        "Extra Trees": ExtraTreesRegressor(n_estimators=300, random_state=rs),
        "Gradient Boosting": GradientBoostingRegressor(random_state=rs),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(
            learning_rate=0.05, random_state=rs),
    }
    comparison = pd.DataFrame(
        {name: cv_scores(pipeline(m), X_train, y_train) for name, m in models.items()}
    ).T.sort_values("cv_rmse")
    comparison.to_csv(OUT / "model_comparison.csv")
    print("\n5-fold cross-validation (training data):\n", comparison.round(4).to_string())

    # Hyperparameter tuning of the strongest model families
    searches = {
        "Random Forest": (RandomForestRegressor(random_state=rs), {
            "model__n_estimators": [300, 500],
            "model__max_features": [0.2, 0.33, 0.5, "sqrt"],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_depth": [None, 16, 24]}),
        "Extra Trees": (ExtraTreesRegressor(random_state=rs), {
            "model__n_estimators": [300, 500],
            "model__max_features": [0.33, 0.5, 0.75, "sqrt"],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_depth": [None, 16, 24]}),
        "SVR (RBF)": (SVR(), {
            "model__C": [0.5, 1, 2, 5],
            "model__gamma": ["scale", 0.03, 0.1, 0.2],
            "model__epsilon": [0.05, 0.1, 0.2, 0.3]}),
    }
    tuned = {}
    for name, (model, grid) in searches.items():
        s = RandomizedSearchCV(pipeline(model), grid, n_iter=10, cv=CV,
                               scoring="neg_root_mean_squared_error",
                               random_state=rs, n_jobs=-1)
        s.fit(X_train, y_train)
        tuned[name] = s
        print(f"Tuned {name}: CV RMSE {-s.best_score_:.4f}  {s.best_params_}")

    best_name = min(tuned, key=lambda n: -tuned[n].best_score_)
    best = tuned[best_name].best_estimator_
    print("\nSelected model (by CV RMSE only):", best_name)

    # Does the extra pre-processing actually help?
    params = best.named_steps["model"]
    ablation = pd.DataFrame({
        label: cv_scores(pipeline(sklearn.clone(params), clip=c, engineer=e), X_train, y_train)
        for label, c, e in (("scaling only", False, False),
                            ("+ outlier clipping", True, False),
                            ("+ engineered features", True, True))}).T
    ablation.to_csv(OUT / "preprocessing_ablation.csv")
    print("\nPre-processing ablation:\n", ablation.round(4).to_string())

    # Keep whichever pre-processing variant cross-validates best (training data only)
    variant = ablation["cv_rmse"].idxmin()
    best = pipeline(sklearn.clone(params),
                    clip=variant != "scaling only",
                    engineer=variant == "+ engineered features").fit(X_train, y_train)
    print("Final pre-processing:", variant)

    # Evaluation on the untouched test set
    pred = best.predict(X_test)
    test = metrics(y_test, pred)
    base = metrics(y_test, np.full(len(y_test), y_train.mean()))
    print("\nTest metrics:", {k: round(v, 4) for k, v in test.items()})
    print("Baseline    :", {k: round(v, 4) for k, v in base.items()})

    by_group = {}
    for label, mask in (("red", X_test.is_red == 1), ("white", X_test.is_red == 0)):
        by_group[label] = {"n": int(mask.sum()), **metrics(y_test[mask], pred[mask.to_numpy()])}
    by_score = pd.DataFrame({"actual": y_test, "abs_error": np.abs(pred - y_test),
                             "predicted": pred}).groupby("actual").agg(
        n=("abs_error", "size"), mean_predicted=("predicted", "mean"),
        mae=("abs_error", "mean"))
    by_score.to_csv(OUT / "error_by_score.csv")
    print("\nBy wine type:", pd.DataFrame(by_group).T.round(3).to_string())
    print("\nError by actual score:\n", by_score.round(3).to_string())

    out = X_test.copy()
    out["actual"], out["predicted"] = y_test, pred.round(3)
    out.to_csv(OUT / "test_predictions.csv", index=False)

    rng = np.random.default_rng(rs)
    plt.figure(figsize=(6.5, 5.5))
    plt.scatter(y_test + rng.uniform(-0.15, 0.15, len(y_test)), pred, s=10, alpha=0.4,
                color="#8b1e3f")
    plt.plot([3, 9], [3, 9], "k--", lw=1, label="perfect prediction")
    plt.xlabel("Actual quality")
    plt.ylabel("Predicted quality")
    plt.title(f"{best_name}: actual vs predicted (test set)")
    plt.legend()
    save("actual_vs_predicted.png")

    plt.figure(figsize=(7, 4.5))
    plt.hist(y_test - pred, bins=40, color="#8b1e3f")
    plt.xlabel("Residual (actual - predicted)")
    plt.ylabel("Wines")
    plt.title("Residual distribution")
    save("residuals.png")

    plt.figure(figsize=(8, 5))
    comparison["cv_rmse"].sort_values(ascending=False).plot.barh(color="#8b1e3f")
    plt.xlabel("Cross-validated RMSE (lower is better)")
    plt.title("Model comparison before tuning")
    save("model_comparison.png")

    # Permutation importance on the original input columns
    perm = permutation_importance(best, X_test, y_test, n_repeats=20, random_state=rs,
                                  scoring="neg_root_mean_squared_error", n_jobs=-1)
    imp = pd.DataFrame({"feature": X.columns, "rmse_increase": perm.importances_mean,
                        "std": perm.importances_std}).sort_values(
        "rmse_increase", ascending=False)
    imp.to_csv(OUT / "feature_importance.csv", index=False)
    print("\nPermutation importance:\n", imp.round(4).to_string(index=False))

    plt.figure(figsize=(8, 5))
    plt.barh(imp.feature[::-1], imp.rmse_increase[::-1], xerr=imp["std"][::-1],
             color="#8b1e3f")
    plt.xlabel("Increase in test RMSE when the feature is shuffled")
    plt.title("Permutation feature importance")
    save("feature_importance.png")

    top = list(imp[imp.feature != "is_red"].feature[:6])
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    disp = PartialDependenceDisplay.from_estimator(
        best, X_train.astype(float), top, ax=ax, grid_resolution=30, n_jobs=-1)
    fig.suptitle("Partial dependence: average predicted quality")
    save("partial_dependence.png")
    print("\nPartial dependence (low -> high end of range):")
    for name, res in zip(top, disp.pd_results):
        curve = res["average"][0]
        grid = res["grid_values"][0]
        print(f"  {name}: x {grid[0]:.3f}->{grid[-1]:.3f}  y {curve[0]:.2f}->{curve[-1]:.2f}"
              f"  (min {curve.min():.2f}, max {curve.max():.2f} at x={grid[curve.argmax()]:.3f})")

    joblib.dump(best, ROOT / "models" / "wine_quality_model.joblib", compress=3)
    with open(OUT / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"model": best_name,
                   "params": tuned[best_name].best_params_,
                   "preprocessing": variant,
                   "cv_rmse": float(ablation.cv_rmse.min()),
                   "test": test, "baseline_test": base, "by_wine_type": by_group,
                   "sklearn_version": sklearn.__version__}, f, indent=2)
    print("\nModel saved to models/wine_quality_model.joblib")


if __name__ == "__main__":
    main()

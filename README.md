# Wine Quality Prediction

A regression model that estimates the sensory quality score (0-10) of Portuguese *Vinho Verde* wine from its physicochemical measurements, and analyses which properties influence the prediction most.

## Results

Final model: **Extra Trees Regressor**, evaluated on 1,064 wines held out from training and model selection.

| Metric | Model | Baseline (predict the mean) |
|---|---|---|
| MAE | **0.523** | 0.695 |
| RMSE | **0.680** | 0.880 |
| R² | **0.402** | 0.000 |
| Exact score after rounding | 57.3% | 43.7% |
| Within ±1 point | 97.0% | 92.7% |

The model is clearly better than the baseline, but it explains only about 40% of the variation in quality. Note that "within ±1" is high even for the baseline, because most wines score 5, 6 or 7.

![Actual vs predicted](outputs/figures/actual_vs_predicted.png)

## Dataset

[UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality): separate red and white files with 11 measurements and a `quality` score (median of at least three expert ratings).

| | Count |
|---|---|
| Raw records | 6,497 (1,599 red, 4,898 white) |
| Missing values | 0 |
| Exact duplicate rows removed | 1,177 |
| Records used | 5,320 (1,359 red, 3,961 white) |

The two files are combined, with an `is_red` column marking the wine type.

## Method

1. **Cleaning.** Duplicates are removed *before* the train/test split, so the same wine cannot appear on both sides.
2. **Outliers.** The IQR rule flags many values (most in fixed acidity, volatile acidity and chlorides). They may be genuine wines, so no rows are deleted. Instead, values are capped at the 0.5th and 99.5th percentiles, learned from training data only.
3. **Split.** 80% training, 20% test, stratified by quality score.
4. **Model comparison.** 5-fold cross-validation on the training data.
5. **Tuning.** Randomised search (10 settings each) for Random Forest, Extra Trees and SVR.
6. **Pre-processing check.** The tuned model is cross-validated with and without clipping and engineered features.
7. **Evaluation.** The selected model is scored on the test set.

### Model comparison (cross-validation, before tuning)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Extra Trees | 0.530 | 0.691 | 0.381 |
| Random Forest | 0.536 | 0.694 | 0.377 |
| SVR (RBF) | 0.526 | 0.696 | 0.373 |
| Hist Gradient Boosting | 0.541 | 0.697 | 0.371 |
| K-Nearest Neighbours | 0.546 | 0.704 | 0.357 |
| Gradient Boosting | 0.548 | 0.705 | 0.356 |
| Linear Regression | 0.560 | 0.724 | 0.321 |
| Ridge | 0.560 | 0.724 | 0.320 |
| Lasso | 0.562 | 0.728 | 0.314 |
| Decision Tree | 0.594 | 0.776 | 0.220 |
| Baseline (mean) | 0.695 | 0.880 | -0.002 |

### Feature engineering

The features tested were total acidity, volatile acid ratio, free SO₂ ratio, bound SO₂, alcohol/density ratio, sugar/alcohol ratio, and log transforms of residual sugar and chlorides.

| Pre-processing (tuned Extra Trees) | CV RMSE |
|---|---|
| Scaling only | 0.6849 |
| + outlier clipping | **0.6834** |
| + engineered features | 0.6861 |

The engineered features did **not** help, so the final model does not use them. A likely reason is that tree ensembles can already combine the original columns. The differences between all three rows are very small.

## Exploratory analysis

![Quality distribution](outputs/figures/quality_distribution.png)

- Scores are imbalanced: 5 and 6 make up most of the data, while only 5 wines score 9.
- Alcohol has the strongest correlation with quality (0.47), followed by density (-0.33), volatile acidity (-0.27) and chlorides (-0.20).
- Alcohol and density are strongly related (-0.67), so they carry overlapping information.

![Correlation heatmap](outputs/figures/correlation_heatmap.png)

## Feature importance

Permutation importance measures how much test RMSE rises when one column is shuffled.

![Feature importance](outputs/figures/feature_importance.png)

| Feature | RMSE increase | Pattern learned by the model |
|---|---|---|
| Alcohol | 0.118 | Higher alcohol, higher predicted quality |
| Volatile acidity | 0.059 | Higher values lower the prediction (it gives a vinegar-like taste) |
| Free sulphur dioxide | 0.039 | Very low levels go with lower predictions |
| Wine type (`is_red`) | 0.036 | Helps the model separate red from white chemistry |
| Density | 0.031 | Denser wines tend to be predicted lower |

Free sulphur dioxide has almost no linear correlation with quality (0.05) but ranks third, which points to a non-linear relationship that linear models miss.

![Partial dependence](outputs/figures/partial_dependence.png)

These are associations in this dataset, not proof of cause. Adding alcohol to a wine would not necessarily make it better. Correlated features also share importance between them.

## Limitations

- **Extreme scores are predicted poorly.** Predictions are pulled towards the middle: wines scoring 3 average a prediction of 5.3, and wines scoring 8 average 6.5.
- **White wine is harder to predict** (RMSE 0.71) than red (0.58).
- Quality is a subjective rating, and the data has no grape variety, vintage, age or price.
- The data covers only *Vinho Verde*, so the model should not be applied to other wines.

## How to run

Requires Python 3.12 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt

python eda.py       # data checks and EDA plots
python train.py     # trains, evaluates and saves the model (several minutes)
python predict.py   # prediction for an example wine
```

To score your own wines, supply a CSV with the 11 measurement columns:

```bash
python predict.py --csv new_wines.csv --wine-type red
```

The trained model is saved at `models/wine_quality_model.joblib`. Load it with the same scikit-learn version (see `requirements.txt`), and only load model files you trust.

## Project structure

```
├── data/              dataset files
├── src/
│   ├── data.py        loading and cleaning
│   └── features.py    custom transformers
├── models/            saved model
├── outputs/           result tables and figures
├── eda.py
├── train.py
├── predict.py
└── requirements.txt
```

## Future work

- Treat the task as ordinal classification.
- Try sample weighting for rare scores.
- Build a small web app around `predict.py`.

## Citation

P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis. *Modeling wine preferences by data mining from physicochemical properties.* Decision Support Systems, 47(4):547-553, 2009.

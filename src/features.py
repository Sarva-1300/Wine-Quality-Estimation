"""Custom transformers. Kept in a module so that the saved model can be re-loaded."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class QuantileClipper(TransformerMixin, BaseEstimator):
    """Cap extreme values at quantiles learned from the training data only."""

    def __init__(self, lower=0.005, upper=0.995):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        self.low_ = X.quantile(self.lower)
        self.high_ = X.quantile(self.upper)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        return X.clip(lower=self.low_, upper=self.high_, axis=1)


class WineFeatureEngineer(TransformerMixin, BaseEstimator):
    """Add chemistry-motivated features and log-transform skewed columns."""

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        X["total_acidity"] = X["fixed_acidity"] + X["volatile_acidity"] + X["citric_acid"]
        X["volatile_acid_ratio"] = X["volatile_acidity"] / X["total_acidity"]
        X["free_so2_ratio"] = X["free_sulfur_dioxide"] / X["total_sulfur_dioxide"]
        X["bound_so2"] = X["total_sulfur_dioxide"] - X["free_sulfur_dioxide"]
        X["alcohol_density_ratio"] = X["alcohol"] / X["density"]
        X["sugar_alcohol_ratio"] = X["residual_sugar"] / X["alcohol"]
        for col in ("residual_sugar", "chlorides"):
            X[col] = np.log1p(X[col])
        return X

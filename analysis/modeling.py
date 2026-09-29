"""
Model definitions shared by scripts 09 (cross-validation) and 10 (projections),
so that both use exactly the same algorithms and settings.

All four models predict a maize share in 0-1:
  GLM : fractional logistic regression on linear + squared terms
  GAM : fractional logistic regression on cubic spline bases (5 knots, L2 penalty)
  RF  : random forest regression
  XGB : gradient boosting, objective reg:logistic
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, SplineTransformer, StandardScaler
from xgboost import XGBRegressor

SEED = 42
MODELS = ["GLM", "GAM", "RF", "XGB"]


class FractionalLogit:
    """Logistic regression for a continuous 0-1 outcome (quasi-binomial):
    each row enters twice, as y=1 with weight share and y=0 with weight 1-share."""

    def __init__(self, features, C):
        self.pipe = make_pipeline(features, LogisticRegression(C=C, max_iter=2000))

    def fit(self, X, y):
        n = len(y)
        Xd = np.vstack([X, X])
        yd = np.r_[np.ones(n), np.zeros(n)]
        w = np.r_[y, 1 - y] + 1e-9
        self.pipe.fit(Xd, yd, logisticregression__sample_weight=w)
        return self

    def predict(self, X):
        return self.pipe.predict_proba(X)[:, 1]


def add_squares(X):
    return np.hstack([X, X ** 2])


def make_model(name):
    if name == "GLM":
        return FractionalLogit(make_pipeline(StandardScaler(), FunctionTransformer(add_squares), StandardScaler()),
                               C=1e3)
    if name == "GAM":
        return FractionalLogit(make_pipeline(StandardScaler(),
                                             SplineTransformer(n_knots=5, degree=3, extrapolation="linear")),
                               C=1.0)
    if name == "RF":
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=20, max_features=0.33,
                                     n_jobs=-1, random_state=SEED)
    if name == "XGB":
        return XGBRegressor(objective="reg:logistic", n_estimators=600, learning_rate=0.05, max_depth=6,
                            subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                            tree_method="hist", n_jobs=-1, random_state=SEED)
    raise ValueError(name)

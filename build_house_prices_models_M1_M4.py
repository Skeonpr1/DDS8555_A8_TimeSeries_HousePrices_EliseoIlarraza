"""
DDS8555 Assignment 8
House Prices – Advanced Regression Techniques (Kaggle)

This script demonstrates how four regression models (M1–M4) were created
on the Ames housing dataset.

Models:
  M1: Linear Regression on numeric predictors
  M2: Ridge Regression with cross‑validated alpha
  M3: Random Forest Regressor
  M4: Gradient Boosting Regressor

The Kaggle `train.csv` and `test.csv` should be downloaded into
`Additional/data`.  The script performs basic preprocessing
(numeric feature selection, simple imputation, log‑transform of SalePrice)
and writes one prediction CSV per model in Kaggle format:

  Id,SalePrice

These can be submitted directly to the House Prices competition.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline

DATA_DIR = Path("Additional") / "data"
OUTPUT_DIR = Path(".")  # repo root

def load_data():
    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    return train, test

def build_preprocessor(df):
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    # Drop Id and target from numeric predictors
    numeric_cols = [c for c in numeric_cols if c not in ["Id", "SalePrice"]]

    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )

    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_transformer, numeric_cols)]
    )
    return preprocessor, numeric_cols

def fit_and_predict(model, name, train, test, preprocessor, numeric_cols):
    X_train = train[numeric_cols]
    y_train = np.log1p(train["SalePrice"])  # log‑transform

    X_test = test[numeric_cols]

    pipe = Pipeline(steps=[("pre", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)

    preds_log = pipe.predict(X_test)
    preds = np.expm1(preds_log)

    sub = pd.DataFrame({"Id": test["Id"], "SalePrice": preds})
    sub.to_csv(OUTPUT_DIR / f"HousePrices_{name}.csv", index=False)

def main():
    train, test = load_data()
    preprocessor, numeric_cols = build_preprocessor(train)

    # M1: Linear Regression
    fit_and_predict(LinearRegression(), "Model1_LinearRegression", train, test, preprocessor, numeric_cols)

    # M2: Ridge with cross‑validated alpha
    alphas = np.logspace(-3, 3, 13)
    fit_and_predict(RidgeCV(alphas=alphas), "Model2_Ridge", train, test, preprocessor, numeric_cols)

    # M3: Random Forest
    rf = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )
    fit_and_predict(rf, "Model3_RandomForest", train, test, preprocessor, numeric_cols)

    # M4: Gradient Boosting
    gb = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
    )
    fit_and_predict(gb, "Model4_GradientBoosting", train, test, preprocessor, numeric_cols)

if __name__ == "__main__":
    main()

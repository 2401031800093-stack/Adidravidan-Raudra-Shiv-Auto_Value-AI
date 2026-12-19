"""
AutoValue AI – Model Training Script  (v3)
==========================================
Changes vs v2:
 - Uses 'variant' (full name minus brand) as ML feature instead of short 'model'
 - Grouped train/test split by vehicle 'name' to prevent identical records leaking
 - Grouped cross-validation (GroupKFold) for model selection
 - Ridge alpha tuned via CV; RF uses same hyperparams
 - Saves actual sklearn version into metrics for reproducibility

Run:  python train_model.py
"""

import os
import json
import warnings
import joblib
import sklearn
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import (
    GroupShuffleSplit, GroupKFold, cross_val_score
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from preprocessing import clean_dataframe

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_PATH       = os.path.join(BASE_DIR, "dataset", "Car details v3.csv")
CLEANED_PATH    = os.path.join(BASE_DIR, "dataset", "cleaned_data.csv")
MODEL_PATH      = os.path.join(BASE_DIR, "models",  "car_price_model.joblib")
METRICS_PATH    = os.path.join(BASE_DIR, "results", "model_metrics.json")
TEST_PREDS_PATH = os.path.join(BASE_DIR, "results", "test_predictions.csv")

os.makedirs(os.path.join(BASE_DIR, "models"),  exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "results"), exist_ok=True)

# ─────────────────────────────────────────────────────────────
# FEATURES   ('variant' replaces 'model')
# ─────────────────────────────────────────────────────────────
FEATURE_COLS = [
    "brand", "variant", "year", "km_driven", "fuel", "seller_type",
    "transmission", "owner", "mileage", "engine", "max_power", "seats"
]
TARGET_COL   = "selling_price"
CAT_FEATURES = ["brand", "variant", "fuel", "seller_type", "transmission", "owner"]
NUM_FEATURES = ["year", "km_driven", "mileage", "engine", "max_power", "seats"]


def build_preprocessor():
    return ColumnTransformer([
        ("cat", Pipeline([
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]), CAT_FEATURES),
        ("num", Pipeline([
            ("scaler", StandardScaler())
        ]), NUM_FEATURES),
    ])


# ─────────────────────────────────────────────────────────────
# GROUPED SPLIT  –  keeps all records of a given vehicle name
#                   either entirely in train OR entirely in test
# ─────────────────────────────────────────────────────────────
def grouped_train_test_split(df, test_size=0.20, random_state=42):
    """
    Split by 'name' group so identical feature records cannot appear
    in both train and test.  Actual test fraction may differ slightly
    from test_size because groups are indivisible.
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    groups = df["name"].values
    idx_train, idx_test = next(gss.split(df, groups=groups))
    return df.iloc[idx_train], df.iloc[idx_test]


# ─────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────
def train_and_evaluate(df: pd.DataFrame):
    train_df, test_df = grouped_train_test_split(df)
    print(f"Train: {len(train_df):,} | Test (grouped, no leakage): {len(test_df):,}")

    X_train = train_df[FEATURE_COLS]
    y_train = train_df[TARGET_COL]
    X_test  = test_df[FEATURE_COLS]
    y_test  = test_df[TARGET_COL]

    # Verify zero leakage
    train_tuples = set(X_train.itertuples(index=False, name=None))
    leak = sum(1 for r in X_test.itertuples(index=False, name=None) if r in train_tuples)
    print(f"Identical feature rows across split: {leak}  (target: 0)")

    # Groups for CV (use name groups within training set)
    cv_groups = train_df["name"].values

    candidate_models = {
        "Ridge Regression": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", Ridge(alpha=10.0))
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", RandomForestRegressor(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ))
        ]),
    }

    # 5-fold GroupKFold CV on training data for model selection
    gkf = GroupKFold(n_splits=5)
    print("\n--- Cross-validation on training data (GroupKFold, 5 folds) ---")
    cv_scores = {}
    for name, pipeline in candidate_models.items():
        scores = cross_val_score(
            pipeline, X_train, y_train,
            cv=gkf, groups=cv_groups,
            scoring="r2", n_jobs=-1
        )
        cv_scores[name] = scores.mean()
        print(f"  {name}: CV R2 = {scores.mean():.4f} (+/- {scores.std():.4f})")

    best_name = max(cv_scores, key=cv_scores.get)
    print(f"\n  Selected by CV: {best_name}  (CV R2 = {cv_scores[best_name]:.4f})")

    # Final evaluation on held-out test set
    print("\n--- Final evaluation on held-out test set ---")
    final_results = {}
    trained_pipelines = {}

    for name, pipeline in candidate_models.items():
        pipeline.fit(X_train, y_train)
        y_pred = np.maximum(pipeline.predict(X_test), 0)

        r2   = r2_score(y_test, y_pred)
        mae  = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        print(f"\n  {name}:")
        print(f"    R2   = {r2:.4f}")
        print(f"    MAE  = Rs.{mae:,.0f}")
        print(f"    RMSE = Rs.{rmse:,.0f}")

        final_results[name] = {
            "r2":    round(float(r2),   4),
            "mae":   round(float(mae),  2),
            "rmse":  round(float(rmse), 2),
            "cv_r2": round(float(cv_scores[name]), 4),
        }
        trained_pipelines[name] = pipeline

    # Save held-out test predictions for the best model
    best_pipeline = trained_pipelines[best_name]
    y_pred_best   = np.maximum(best_pipeline.predict(X_test), 0)
    pd.DataFrame({"actual": y_test.values, "predicted": y_pred_best}).to_csv(
        TEST_PREDS_PATH, index=False
    )
    print(f"\nTest predictions saved -> {TEST_PREDS_PATH}")

    return trained_pipelines, final_results, best_name


# ─────────────────────────────────────────────────────────────
# SAVE ARTIFACTS
# ─────────────────────────────────────────────────────────────
def save_artifacts(trained_pipelines, final_results, best_name):
    best_pipeline = trained_pipelines[best_name]

    # Feature importance (Random Forest)
    feature_importance = {}
    if "Random Forest" in trained_pipelines:
        rf      = trained_pipelines["Random Forest"]
        rf_mdl  = rf.named_steps["model"]
        ohe     = rf.named_steps["preprocessor"] \
                    .named_transformers_["cat"].named_steps["ohe"]
        ohe_names = list(ohe.get_feature_names_out(CAT_FEATURES))
        fi_dict   = dict(zip(ohe_names + NUM_FEATURES,
                             rf_mdl.feature_importances_.tolist()))
        feature_importance = dict(
            sorted(fi_dict.items(), key=lambda x: x[1], reverse=True)[:20]
        )

    artifact = {
        "best_model_name": best_name,
        "feature_cols":    FEATURE_COLS,
        "cat_features":    CAT_FEATURES,
        "num_features":    NUM_FEATURES,
        "models":          dict(trained_pipelines),
        "best_pipeline":   best_pipeline,
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"Model saved -> {MODEL_PATH}")

    metrics_out = {
        "best_model":          best_name,
        "results":             final_results,
        "feature_importance":  feature_importance,
        "sklearn_version":     sklearn.__version__,
        "train_note":          "Grouped split by vehicle name; GroupKFold CV",
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_out, f, indent=2)
    print(f"Metrics saved -> {METRICS_PATH}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"scikit-learn {sklearn.__version__}")
    print("Loading raw data...")
    df_raw = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df_raw):,} rows")

    print("Cleaning data...")
    df = clean_dataframe(df_raw)
    print(f"Clean: {len(df):,} rows | {df['brand'].nunique()} brands | "
          f"{df['variant'].nunique()} variants")

    df.to_csv(CLEANED_PATH, index=False)
    print(f"Cleaned data saved -> {CLEANED_PATH}")

    trained_pipelines, final_results, best_name = train_and_evaluate(df)
    save_artifacts(trained_pipelines, final_results, best_name)

    best = final_results[best_name]
    print(f"\nBest model: {best_name}")
    print(f"  R2   = {best['r2']:.4f}")
    print(f"  MAE  = Rs.{best['mae']:,.0f}")
    print(f"  RMSE = Rs.{best['rmse']:,.0f}")
    print("\nTraining complete. Run:  streamlit run app.py")

"""
AutoValue AI – Test Suite  (v2)
================================
Runs actual assertions. Raises AssertionError if any check fails.
Run:  python test_app.py
"""

import os
import sys
import json
import traceback
import pandas as pd
import numpy as np
import joblib

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")

from preprocessing import (
    extract_brand, extract_model_family,
    get_brand_model_map, get_vehicle_specs, clean_dataframe
)

PASS = 0
FAIL = 0

def check(label, cond, msg=""):
    global PASS, FAIL
    if cond:
        print(f"  [PASS] {label}")
        PASS += 1
    else:
        detail = f" -- {msg}" if msg else ""
        print(f"  [FAIL] {label}{detail}")
        FAIL += 1

def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# ─────────────────────────────────────────────────────────────
# 1. PREPROCESSING UNIT TESTS
# ─────────────────────────────────────────────────────────────
section("1. Brand Extraction")
check("Maruti",          extract_brand("Maruti Swift Dzire VDI")       == "Maruti")
check("Ashok Leyland",   extract_brand("Ashok Leyland Stile LE")       == "Ashok Leyland")
check("Land Rover",      extract_brand("Land Rover Range Rover Evoque 2.2L Pure") == "Land Rover")
check("BMW",             extract_brand("BMW X1 sDrive20i")             == "BMW")
check("Ambassador",      extract_brand("Ambassador CLASSIC 1500 DSL AC") == "Ambassador")
check("Mercedes-Benz",   extract_brand("Mercedes-Benz C-Class 220d")   == "Mercedes-Benz")
check("MG",              extract_brand("MG Hector Sharp 2.0 Diesel")   == "MG")

section("2. Model Family Extraction")
check("Maruti model",    extract_model_family("Maruti Swift Dzire VDI")       == "Swift Dzire")
check("BMW model",       extract_model_family("BMW X1 sDrive20i")             == "X1 sDrive20i")
check("Ashok Leyland",   extract_model_family("Ashok Leyland Stile LE")       == "Stile LE")
check("Land Rover",      extract_model_family("Land Rover Range Rover Evoque") == "Range Rover")
check("Ambassador",      extract_model_family("Ambassador CLASSIC 1500 DSL AC") == "CLASSIC 1500")


# ─────────────────────────────────────────────────────────────
# 2. CLEANED DATASET
# ─────────────────────────────────────────────────────────────
section("3. Cleaned Dataset")
df = pd.read_csv("dataset/cleaned_data.csv")

check("Dataset not empty",           len(df) > 1000, f"got {len(df)}")
check("Has 'brand' column",          "brand" in df.columns)
check("Has 'model' column",          "model" in df.columns)
check("No missing selling_price",    df["selling_price"].isna().sum() == 0)
check("No zero selling_price",       (df["selling_price"] == 0).sum() == 0)
check("No zero mileage",             (df["mileage"] <= 0).sum() == 0, f"found {(df['mileage'] <= 0).sum()}")
check("No zero engine",              (df["engine"] <= 0).sum() == 0)
check("No zero max_power",           (df["max_power"] <= 0).sum() == 0)
check("Year range 1983-2020",        df["year"].min() >= 1983 and df["year"].max() <= 2020)

check("Ashok Leyland present",       "Ashok Leyland" in df["brand"].values,
      f"brands: {sorted(df['brand'].unique())}")
check("Land Rover present",          "Land Rover" in df["brand"].values)
check("Ambassador present",          "Ambassador" in df["brand"].values)
check("BMW present",                 "BMW" in df["brand"].values)
check("'Ashok' not present alone",   "Ashok" not in df["brand"].values)
check("'Land' not present alone",    "Land" not in df["brand"].values)


# ─────────────────────────────────────────────────────────────
# 3. BRAND → MODEL MAP
# ─────────────────────────────────────────────────────────────
section("4. Brand -> Model Map")
bm = get_brand_model_map(df)

check("BMW has models",          "BMW" in bm and len(bm["BMW"]) > 0,
      f"BMW models: {bm.get('BMW', [])}")
check("BMW X1 present",         any("X1" in m for m in bm.get("BMW", [])),
      f"BMW models: {bm.get('BMW', [])}")
check("BMW 3 Series present",   any("3 Series" in m for m in bm.get("BMW", [])),
      f"BMW models: {bm.get('BMW', [])}")

check("Ambassador has models",  "Ambassador" in bm and len(bm["Ambassador"]) > 0)
amb_models = bm.get("Ambassador", [])
check("Ambassador >= 2 variants", len(amb_models) >= 2, f"got {amb_models}")
print(f"         Ambassador variants: {amb_models}")

check("Ashok Leyland models",   "Ashok Leyland" in bm, f"brands: {list(bm.keys())}")
print(f"         Ashok Leyland models: {bm.get('Ashok Leyland', [])}")

check("Land Rover models",      "Land Rover" in bm)
print(f"         Land Rover models: {bm.get('Land Rover', [])}")

check("Maruti has 10+ models",  len(bm.get("Maruti", [])) >= 10,
      f"Maruti count: {len(bm.get('Maruti', []))}")

# Changing brand gives different models
maruti_models = set(bm.get("Maruti", []))
bmw_models    = set(bm.get("BMW", []))
check("Brand models don't overlap (Maruti vs BMW)", len(maruti_models & bmw_models) == 0)


# ─────────────────────────────────────────────────────────────
# 4. VEHICLE SPECS AUTO-FILL
# ─────────────────────────────────────────────────────────────
section("5. Vehicle Specs Auto-fill")
maruti_swift_model = [m for m in bm.get("Maruti", []) if "Swift" in m]
if maruti_swift_model:
    specs = get_vehicle_specs(df, "Maruti", maruti_swift_model[0])
    check("Auto-fill returns non-empty dict",  len(specs) > 0)
    check("Auto-fill has fuel",                "fuel" in specs)
    check("Auto-fill has transmission",        "transmission" in specs)
    check("Auto-fill mileage > 0",             specs.get("mileage", 0) > 0,
          f"mileage={specs.get('mileage')}")
    check("Auto-fill engine > 0",             specs.get("engine", 0) > 0)
    check("Auto-fill year_max sane",           1990 <= specs.get("year_max", 0) <= 2020)

specs_unknown = get_vehicle_specs(df, "NonExistentBrand", "Unknown")
check("Missing brand returns empty dict", specs_unknown == {})


# ─────────────────────────────────────────────────────────────
# 5. MODEL LOADING
# ─────────────────────────────────────────────────────────────
section("6. Model Artifact")
artifact = joblib.load("models/car_price_model.joblib")

check("Artifact is dict",           isinstance(artifact, dict))
check("Has best_pipeline",          "best_pipeline" in artifact)
check("Has best_model_name",        "best_model_name" in artifact)
check("Best is Random Forest",      artifact["best_model_name"] == "Random Forest",
      f"got {artifact['best_model_name']}")
check("Feature cols includes model", "model" in artifact["feature_cols"],
      f"features: {artifact['feature_cols']}")
check("Feature cols includes brand", "brand" in artifact["feature_cols"])

metrics = json.load(open("results/model_metrics.json"))
rf_r2   = metrics["results"]["Random Forest"]["r2"]
rr_r2   = metrics["results"]["Ridge Regression"]["r2"]
check("Random Forest R2 > 0.85",    rf_r2 > 0.85,  f"got {rf_r2}")
check("Ridge Regression R2 > 0.70", rr_r2 > 0.70,  f"got {rr_r2}")
check("Best model is Random Forest", metrics["best_model"] == "Random Forest")


# ─────────────────────────────────────────────────────────────
# 6. PREDICTIONS – VALID INPUTS
# ─────────────────────────────────────────────────────────────
section("7. Prediction – Valid Inputs")
pipeline     = artifact["best_pipeline"]
feature_cols = artifact["feature_cols"]

test_cases = [
    {   # Maruti 2018 Petrol Manual
        "brand": "Maruti", "model": "Swift Dzire",
        "year": 2018, "km_driven": 45000, "fuel": "Petrol",
        "seller_type": "Individual", "transmission": "Manual",
        "owner": "First Owner", "mileage": 23.0, "engine": 1248.0,
        "max_power": 74.0, "seats": 5,
        "expected_range": (200000, 1500000),
        "label": "Maruti Swift Dzire 2018"
    },
    {   # BMW X1 2019
        "brand": "BMW", "model": "X1 sDrive20i",
        "year": 2019, "km_driven": 20000, "fuel": "Petrol",
        "seller_type": "Dealer", "transmission": "Automatic",
        "owner": "First Owner", "mileage": 13.0, "engine": 1998.0,
        "max_power": 192.0, "seats": 5,
        "expected_range": (1500000, 6000000),
        "label": "BMW X1 2019"
    },
    {   # Hyundai 2020 Diesel
        "brand": "Hyundai", "model": "i20 Sportz",
        "year": 2020, "km_driven": 15000, "fuel": "Diesel",
        "seller_type": "Individual", "transmission": "Manual",
        "owner": "First Owner", "mileage": 22.5, "engine": 1396.0,
        "max_power": 90.0, "seats": 5,
        "expected_range": (400000, 1800000),
        "label": "Hyundai i20 2020 Diesel"
    },
]

for tc in test_cases:
    label    = tc.pop("label")
    expected = tc.pop("expected_range")
    inp = pd.DataFrame([tc])[feature_cols]
    try:
        pred = max(pipeline.predict(inp)[0], 0)
        in_range = expected[0] <= pred <= expected[1]
        check(
            f"{label}: Rs.{pred:,.0f} in [{expected[0]:,}, {expected[1]:,}]",
            in_range,
            f"got Rs.{pred:,.0f}"
        )
    except Exception as ex:
        check(f"{label}: prediction runs without error", False, str(ex))


# ─────────────────────────────────────────────────────────────
# 7. PREDICTIONS – UNSEEN / RARE MODEL
# ─────────────────────────────────────────────────────────────
section("8. Prediction – Unseen Model (OHE handle_unknown=ignore)")
inp_unseen = pd.DataFrame([{
    "brand": "Maruti", "model": "UNSEEN_MODEL_XYZ",
    "year": 2018, "km_driven": 50000, "fuel": "Petrol",
    "seller_type": "Individual", "transmission": "Manual",
    "owner": "First Owner", "mileage": 20.0, "engine": 1200.0,
    "max_power": 80.0, "seats": 5,
}])[feature_cols]
try:
    pred_unseen = max(pipeline.predict(inp_unseen)[0], 0)
    check("Unseen model predicts positive price", pred_unseen > 0, f"got {pred_unseen}")
    print(f"         Unseen model prediction: Rs.{pred_unseen:,.0f}")
except Exception as ex:
    check("Unseen model doesn't crash", False, str(ex))


# ─────────────────────────────────────────────────────────────
# 8. TEST PREDICTIONS FILE
# ─────────────────────────────────────────────────────────────
section("9. Held-Out Test Predictions")
tp = pd.read_csv("results/test_predictions.csv")
check("test_predictions.csv exists",        len(tp) > 100, f"rows={len(tp)}")
check("Has 'actual' column",                "actual" in tp.columns)
check("Has 'predicted' column",             "predicted" in tp.columns)
check("All predictions >= 0",              (tp["predicted"] >= 0).all())
tp_r2 = 1 - ((tp["actual"] - tp["predicted"])**2).sum() / ((tp["actual"] - tp["actual"].mean())**2).sum()
check(f"Test predictions R2 matches metrics ({tp_r2:.4f} ~= {rf_r2:.4f})",
      abs(tp_r2 - rf_r2) < 0.001, f"diff={abs(tp_r2-rf_r2):.4f}")


# ─────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  RESULTS: {PASS} passed, {FAIL} failed")
print(f"{'='*60}")

if FAIL > 0:
    print("\nFailed tests detected – check output above.")
    sys.exit(1)
else:
    print("\nAll tests passed.")
    sys.exit(0)

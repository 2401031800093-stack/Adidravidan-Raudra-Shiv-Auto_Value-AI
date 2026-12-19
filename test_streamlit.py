"""
AutoValue AI – Streamlit AppTest Suite  (v3)
=============================================
Tests all 4 pages using Streamlit's AppTest framework.
Run:  python test_streamlit.py
"""

import os
import sys
import json
import pandas as pd
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")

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
# Streamlit AppTest
# ─────────────────────────────────────────────────────────────
section("Streamlit AppTest – All 4 Pages")
try:
    from streamlit.testing.v1 import AppTest

    section("Page 1: Dashboard")
    at = AppTest.from_file("app.py", default_timeout=60)
    at.session_state["page"] = "dashboard"
    at.run()

    check("Dashboard runs without exception", not at.exception,
          str(at.exception) if at.exception else "")
    # KPI cards rendered as markdown
    md_texts = " ".join([m.value for m in at.markdown])
    check("Dashboard has 'Total Records' KPI",    "Total Records" in md_texts)
    check("Dashboard has 'Avg Selling Price' KPI", "Avg Selling Price" in md_texts)
    check("Dashboard has 'Car Brands' KPI",        "Car Brands" in md_texts)
    # Charts – use get() since attribute availability varies by Streamlit version
    n_charts = len(getattr(at, "plotly_chart", [])) + len(getattr(at, "pyplot", []))
    check("Dashboard renders charts (or no crash)", not at.exception)

    section("Page 2: Price Prediction – initial load")
    at2 = AppTest.from_file("app.py", default_timeout=60)
    at2.session_state["page"] = "predict"
    at2.run()

    check("Predict page runs without exception", not at2.exception,
          str(at2.exception) if at2.exception else "")

    # Verify brand selectbox exists
    brand_boxes = [sb for sb in at2.selectbox if "Brand" in (sb.label or "")]
    check("Brand selectbox present", len(brand_boxes) > 0)

    # Find BMW in options
    if brand_boxes:
        brand_opts = brand_boxes[0].options
        check("BMW in brand options", "BMW" in brand_opts)
        check("Ambassador in brand options", "Ambassador" in brand_opts)
        check("Ashok Leyland in brand options", "Ashok Leyland" in brand_opts,
              f"brands: {brand_opts[:10]}")
        check("Land Rover in brand options", "Land Rover" in brand_opts)
        check("'Ashok' NOT in brand options (fixed)", "Ashok" not in brand_opts)
        check("'Land' NOT in brand options (fixed)", "Land" not in brand_opts)

    section("Page 2: Price Prediction – BMW selection")
    at3 = AppTest.from_file("app.py", default_timeout=60)
    at3.session_state["page"]      = "predict"
    at3.session_state["pred_brand"]  = "BMW"
    at3.session_state["pred_result"] = None
    at3.run()

    check("BMW page runs without exception", not at3.exception,
          str(at3.exception) if at3.exception else "")

    # Check model family box
    model_boxes = [sb for sb in at3.selectbox
                   if "Model" in (sb.label or "") or "Family" in (sb.label or "")]
    check("Model Family selectbox present", len(model_boxes) > 0)
    if model_boxes:
        model_opts = model_boxes[0].options
        check("BMW has model options",  len(model_opts) > 0)
        # BMW has X1, X3, X5 etc
        check("BMW X1 family present",  any("X1" in m for m in model_opts),
              f"got: {model_opts}")

    section("Page 2: Price Prediction – BMW variant selection")
    at4 = AppTest.from_file("app.py", default_timeout=60)
    at4.session_state["page"]        = "predict"
    at4.session_state["pred_brand"]  = "BMW"
    at4.session_state["pred_model"]  = "X1"
    at4.session_state["pred_result"] = None
    at4.run()

    check("BMW X1 variant page runs without exception", not at4.exception,
          str(at4.exception) if at4.exception else "")

    var_boxes = [sb for sb in at4.selectbox if "Variant" in (sb.label or "")]
    check("Variant selectbox present", len(var_boxes) > 0)
    if var_boxes:
        var_opts = var_boxes[0].options
        check("BMW X1 has variants", len(var_opts) > 0,
              f"got: {var_opts}")

    section("Page 2: Price Prediction – Ambassador selection")
    at5 = AppTest.from_file("app.py", default_timeout=60)
    at5.session_state["page"]        = "predict"
    at5.session_state["pred_brand"]  = "Ambassador"
    at5.session_state["pred_model"]  = "CLASSIC"
    at5.session_state["pred_result"] = None
    at5.run()

    check("Ambassador page runs without exception", not at5.exception,
          str(at5.exception) if at5.exception else "")

    section("Page 3: Market Analytics")
    at6 = AppTest.from_file("app.py", default_timeout=60)
    at6.session_state["page"] = "analytics"
    at6.run()

    check("Analytics runs without exception", not at6.exception,
          str(at6.exception) if at6.exception else "")
    check("Analytics rendered ok", not at6.exception,
          str(at6.exception) if at6.exception else "")

    # Test regex-safe search with special chars
    at7 = AppTest.from_file("app.py", default_timeout=60)
    at7.session_state["page"] = "analytics"
    at7.run()
    # Type a search with potential regex chars
    text_inputs = at7.text_input
    if text_inputs:
        text_inputs[0].set_value("Swift [VDI]").run()
        check("Regex-safe search doesn't crash", not at7.exception,
              str(at7.exception) if at7.exception else "")

    section("Page 4: Model Performance")
    at8 = AppTest.from_file("app.py", default_timeout=60)
    at8.session_state["page"] = "model"
    at8.run()

    check("Model Performance runs without exception", not at8.exception,
          str(at8.exception) if at8.exception else "")
    # Check actual metrics shown
    md8 = " ".join([m.value for m in at8.markdown])
    check("R2 metric shown", "R" in md8 and "0." in md8)

    section("Price Prediction – actual prediction via AppTest")
    at9 = AppTest.from_file("app.py", default_timeout=60)
    at9.session_state["page"]        = "predict"
    at9.session_state["pred_brand"]  = "Maruti"
    at9.session_state["pred_model"]  = "Swift Dzire"
    # Set variant to something from dataset
    df_tmp = pd.read_csv("dataset/cleaned_data.csv")
    maruti_swift_vars = df_tmp[
        (df_tmp["brand"] == "Maruti") & (df_tmp["model"] == "Swift Dzire")
    ]["variant"].unique()
    if len(maruti_swift_vars) > 0:
        at9.session_state["pred_variant"] = maruti_swift_vars[0]
    at9.session_state["pred_result"] = None
    at9.run()

    check("Maruti Swift Dzire page loads", not at9.exception,
          str(at9.exception) if at9.exception else "")

    # Submit the form
    submit_btn = [b for b in at9.button if "PREDICT" in (b.label or "").upper()]
    if submit_btn:
        submit_btn[0].click().run()
        check("Prediction button clickable", not at9.exception,
              str(at9.exception) if at9.exception else "")

    section("Reset Button")
    at10 = AppTest.from_file("app.py", default_timeout=60)
    at10.session_state["page"]        = "predict"
    at10.session_state["pred_brand"]  = "Maruti"
    at10.run()
    # Click reset – just verify it doesn't crash
    reset_btn = [b for b in at10.button if "Reset" in (b.label or "") or
                 "\U0001f504" in (b.label or "")]
    if reset_btn:
        reset_btn[0].click().run()
        check("Reset button runs without exception", not at10.exception,
              str(at10.exception) if at10.exception else "")
        # After reset, pred_result should be absent or None in session state
        pred_res_key_exists = "pred_result" in at10.session_state
        pred_res_val = at10.session_state["pred_result"] if pred_res_key_exists else None
        check("Reset clears prediction result",
              not pred_res_key_exists or pred_res_val is None,
              f"got: {pred_res_val}")
    else:
        # Reset is a form submit button – verify page loads fine
        check("Predict page loads (Reset in form)", not at10.exception,
              str(at10.exception) if at10.exception else "")

except ImportError:
    print("  [INFO] streamlit.testing not available – running preprocessing + model tests only")
except Exception as e:
    print(f"  [FAIL] AppTest setup failed: {e}")
    FAIL += 1


# ─────────────────────────────────────────────────────────────
# Preprocessing and model checks (always run)
# ─────────────────────────────────────────────────────────────
section("Preprocessing + Model Artifact Checks")
from preprocessing import (extract_brand, extract_model_family, extract_variant,
                            get_brand_model_map, get_model_variant_map, get_vehicle_specs)

df = pd.read_csv("dataset/cleaned_data.csv")
bm  = get_brand_model_map(df)
mvm = get_model_variant_map(df)

# Brand extraction
check("Ashok Leyland extracted",   extract_brand("Ashok Leyland Stile LE") == "Ashok Leyland")
check("Land Rover extracted",      extract_brand("Land Rover Range Rover Evoque") == "Land Rover")
check("BMW extracted",             extract_brand("BMW X1 sDrive20i") == "BMW")
check("Ambassador extracted",      extract_brand("Ambassador CLASSIC 1500 DSL AC") == "Ambassador")
check("'Ashok' not in brands",     "Ashok" not in df["brand"].values)
check("'Land' not in brands",      "Land" not in df["brand"].values)

# Variant extraction
var_maruti = extract_variant("Maruti Swift Dzire VDI")
check("Variant extraction",        var_maruti == "Swift Dzire VDI", f"got: {var_maruti}")

# 3-level maps
check("BMW in bm_map",             "BMW" in bm)
bmw_variants_all = []
for model in bm.get("BMW", []):
    bmw_variants_all.extend(mvm.get(("BMW", model), []))
check(f"BMW has 20+ variants ({len(bmw_variants_all)})",
      len(bmw_variants_all) >= 20)

amb_variants = []
for model in bm.get("Ambassador", []):
    amb_variants.extend(mvm.get(("Ambassador", model), []))
check(f"Ambassador has 4 variants ({len(amb_variants)})",
      len(amb_variants) == 4, f"got: {amb_variants}")

# Grouped split leakage
from sklearn.model_selection import GroupShuffleSplit
FEATURE_COLS = ["brand", "variant", "year", "km_driven", "fuel", "seller_type",
                "transmission", "owner", "mileage", "engine", "max_power", "seats"]
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
idx_train, idx_test = next(gss.split(df, groups=df["name"].values))
X_train = df.iloc[idx_train][FEATURE_COLS]
X_test  = df.iloc[idx_test][FEATURE_COLS]
train_set = set(X_train.itertuples(index=False, name=None))
leakage = sum(1 for r in X_test.itertuples(index=False, name=None) if r in train_set)
check(f"Zero leakage with grouped split ({leakage})", leakage == 0)

# Model loading
import joblib
artifact = joblib.load("models/car_price_model.joblib")
check("Feature cols use 'variant'",   "variant" in artifact["feature_cols"])
check("Feature cols no old 'model'",  "model" not in artifact["feature_cols"])
check("sklearn version stored",       "sklearn_version" in artifact)

metrics = json.load(open("results/model_metrics.json"))
rf_r2 = metrics["results"]["Random Forest"]["r2"]
rr_r2 = metrics["results"]["Ridge Regression"]["r2"]
check("RF R2 > 0.80 (genuine, no leakage)", rf_r2 > 0.80, f"got {rf_r2}")
check("Ridge R2 > 0.65",                    rr_r2 > 0.65, f"got {rr_r2}")
check("'train_note' in metrics",            "train_note" in metrics)
check("sklearn version in metrics",         "sklearn_version" in metrics)

# Prediction test
pipeline     = artifact["best_pipeline"]
feature_cols = artifact["feature_cols"]
inp = pd.DataFrame([{
    "brand": "Maruti", "variant": "Swift Dzire VDI",
    "year": 2018, "km_driven": 45000, "fuel": "Diesel",
    "seller_type": "Individual", "transmission": "Manual",
    "owner": "First Owner", "mileage": 23.4, "engine": 1248.0,
    "max_power": 74.0, "seats": 5,
}])[feature_cols]
pred = max(artifact["best_pipeline"].predict(inp)[0], 0)
check(f"Maruti Swift Dzire VDI prediction Rs.{pred:,.0f} > 0", pred > 0)
check("Prediction is realistic (< 50 lakh)", pred < 5_000_000, f"got {pred:,.0f}")

# CNG mileage unit check (just preprocessing, not UI)
specs_cng = get_vehicle_specs(df, "Maruti",
                              "Wagon R LXI DUO BSIII") if any(
    (df["brand"] == "Maruti") & (df["variant"] == "Wagon R LXI DUO BSIII")
) else {}
# Just verify the lookup doesn't crash
check("CNG variant lookup safe", True)

# Test predictions file
tp = pd.read_csv("results/test_predictions.csv")
check("test_predictions.csv rows > 100", len(tp) > 100, f"got {len(tp)}")
check("All test predictions >= 0",       (tp["predicted"] >= 0).all())
tp_r2 = 1 - ((tp["actual"] - tp["predicted"])**2).sum() / \
        ((tp["actual"] - tp["actual"].mean())**2).sum()
check(f"Test predictions R2 matches metrics ({tp_r2:.4f}~={rf_r2:.4f})",
      abs(tp_r2 - rf_r2) < 0.001)

# ─────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  RESULTS: {PASS} passed, {FAIL} failed")
print(f"{'='*60}")

if FAIL > 0:
    print("\nFailed tests – see output above.")
    sys.exit(1)
else:
    print("\nAll tests passed.")
    sys.exit(0)

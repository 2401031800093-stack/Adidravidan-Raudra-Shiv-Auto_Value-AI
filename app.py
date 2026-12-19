"""
AutoValue AI – Intelligent Used Car Price Prediction System  (v3)
=================================================================
Multi-page Streamlit application.

Pages:
  1. Dashboard        – Overview KPIs and charts
  2. Price Prediction – Brand→Model→Variant 3-level selection, spec auto-fill
  3. Market Analytics – Interactive Plotly charts with literal-string safe search
  4. Model Performance – Grouped-split evaluation results

Run:  streamlit run app.py
"""

import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from preprocessing import (
    clean_dataframe,
    get_brand_model_map,
    get_model_variant_map,
    get_vehicle_specs,
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_PATH       = os.path.join(BASE_DIR, "dataset", "cleaned_data.csv")
RAW_DATA_PATH   = os.path.join(BASE_DIR, "dataset", "Car details v3.csv")
MODEL_PATH      = os.path.join(BASE_DIR, "models",  "car_price_model.joblib")
METRICS_PATH    = os.path.join(BASE_DIR, "results", "model_metrics.json")
TEST_PREDS_PATH = os.path.join(BASE_DIR, "results", "test_predictions.csv")
LOGO_PATH       = os.path.join(BASE_DIR, "assets",  "logo.svg")

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AutoValue AI",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────
GLOBAL_CSS = """
<style>
[data-testid="stAppViewContainer"] { background: #0B1120; }
[data-testid="stSidebar"]          { background: #111827 !important; }
[data-testid="stSidebar"] *        { color: #F8FAFC !important; }
header[data-testid="stHeader"]     { background: #0B1120; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

/* KPI cards */
.kpi-row { display: flex; gap: 14px; flex-wrap: wrap; margin-bottom: 20px; }
.kpi-box {
    flex: 1; min-width: 140px;
    background: #1E293B;
    border: 1px solid #2563EB44;
    border-radius: 14px;
    padding: 18px 12px;
    text-align: center;
}
.kpi-icon { font-size: 1.7rem; margin-bottom: 4px; }
.kpi-val  { font-size: 1.6rem; font-weight: 800; color: #38BDF8; }
.kpi-lbl  { font-size: 0.72rem; color: #94A3B8; margin-top: 2px; }

/* Section headers */
.sec-hdr {
    font-size: 1.15rem; font-weight: 700; color: #F8FAFC;
    border-left: 4px solid #2563EB;
    padding-left: 12px; margin: 18px 0 8px;
}

/* Prediction result card */
.pred-card {
    background: linear-gradient(135deg, #0F3460 0%, #1E293B 100%);
    border: 2px solid #2563EB;
    border-radius: 20px;
    padding: 28px 20px;
    text-align: center;
    margin-top: 14px;
}
.pred-price { font-size: 2.8rem; font-weight: 900; color: #22C55E; line-height: 1; }
.pred-lakh  { font-size: 1rem; color: #38BDF8; margin-top: 6px; }
.pred-note  { font-size: 0.72rem; color: #64748B; margin-top: 10px; }

/* Metric cards */
.metric-card {
    background: #1E293B; border: 1px solid #334155;
    border-radius: 12px; padding: 16px; margin-bottom: 10px;
}
.metric-card.best { border-color: #22C55E; }
.metric-name { font-size: 1rem; font-weight: 700; color: #F8FAFC; }
.metric-val  { font-size: 1.4rem; font-weight: 800; color: #38BDF8; }
.metric-sub  { font-size: 0.72rem; color: #94A3B8; }

/* Autofill info box */
.autofill-box {
    background: #1E293B; border: 1px solid #2563EB44;
    border-radius: 10px; padding: 10px 14px; margin: 8px 0;
    font-size: 0.82rem; color: #94A3B8;
}

/* Badge */
.badge {
    display: inline-block; background: #2563EB22;
    border: 1px solid #2563EB; color: #38BDF8;
    border-radius: 20px; padding: 2px 10px; font-size: 0.72rem;
}
.badge-warn {
    display: inline-block; background: #F59E0B22;
    border: 1px solid #F59E0B; color: #F59E0B;
    border-radius: 20px; padding: 2px 10px; font-size: 0.72rem;
}

[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
</style>
"""
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# DATA & MODEL LOADING
# ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return clean_dataframe(pd.read_csv(RAW_DATA_PATH))


@st.cache_resource(show_spinner=False)
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_metrics():
    if not os.path.exists(METRICS_PATH):
        return None
    with open(METRICS_PATH) as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_test_predictions():
    if not os.path.exists(TEST_PREDS_PATH):
        return None
    return pd.read_csv(TEST_PREDS_PATH)


# Cache the lookup maps (computed once per session)
@st.cache_data(show_spinner=False)
def build_lookup_maps(df: pd.DataFrame):
    bm  = get_brand_model_map(df)
    mvm = get_model_variant_map(df)
    return bm, mvm


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def fmt_inr(val: float) -> str:
    val = max(int(val), 0)
    if val >= 10_000_000:
        return f"\u20b9{val/10_000_000:.2f} Cr"
    elif val >= 100_000:
        return f"\u20b9{val/100_000:.2f} L"
    else:
        return f"\u20b9{val:,}"


def to_lakhs(val: float) -> str:
    return f"{max(val, 0)/100_000:.2f} Lakhs"


PLOTLY_LAYOUT = dict(
    paper_bgcolor="#0B1120",
    plot_bgcolor="#111827",
    font=dict(color="#F8FAFC", family="Segoe UI, sans-serif"),
    margin=dict(l=20, r=20, t=40, b=20),
)


# ─────────────────────────────────────────────────────────────
# SIDEBAR  &  NAVIGATION
# ─────────────────────────────────────────────────────────────
def render_sidebar(df: pd.DataFrame):
    with st.sidebar:
        if os.path.exists(LOGO_PATH):
            with open(LOGO_PATH) as f:
                st.markdown(f.read(), unsafe_allow_html=True)
        else:
            st.markdown("## \U0001f697 AutoValue AI")

        st.markdown("<hr style='border-color:#1E293B'>", unsafe_allow_html=True)

        pages = {
            "\U0001f3e0  Dashboard":        "dashboard",
            "\U0001f52e  Price Prediction":  "predict",
            "\U0001f4ca  Market Analytics": "analytics",
            "\U0001f916  Model Performance": "model",
        }
        if "page" not in st.session_state:
            st.session_state["page"] = "dashboard"

        cur_page = st.session_state["page"]
        for label, key in pages.items():
            if cur_page == key:
                # Active page: show styled div + a regular button (active styling via CSS)
                st.markdown(
                    f"<div style='background:#2563EB;border-radius:8px;"
                    f"padding:7px 14px;margin:2px 0;font-weight:700;"
                    f"color:#fff;'>{label}</div>",
                    unsafe_allow_html=True,
                )
            else:
                if st.button(label, key=f"nav_{key}", use_container_width=True):
                    st.session_state["page"] = key
                    for k in ["pred_brand", "pred_model", "pred_variant", "pred_result"]:
                        st.session_state.pop(k, None)
                    st.rerun()

        st.markdown("<hr style='border-color:#1E293B'>", unsafe_allow_html=True)
        yr_min = int(df["year"].min())
        yr_max = int(df["year"].max())
        st.markdown(
            f"<div style='color:#64748B;font-size:0.72rem;'>"
            f"\U0001f4c1 {len(df):,} vehicles<br>"
            f"\U0001f3f7 {df['brand'].nunique()} brands<br>"
            f"\U0001f4c5 {yr_min}\u2013{yr_max}<br>"
            f"<span style='color:#F59E0B;'>"
            f"\u26a0\ufe0f Historical data only</span></div>",
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────
# PAGE 1 – DASHBOARD
# ─────────────────────────────────────────────────────────────
def page_dashboard(df: pd.DataFrame):
    st.markdown(
        "<h1 style='color:#F8FAFC;font-size:1.9rem;font-weight:800;'>"
        "\U0001f697 AutoValue AI "
        "<span style='color:#38BDF8;font-size:0.95rem;font-weight:400;'>"
        "Dashboard</span></h1>",
        unsafe_allow_html=True,
    )
    yr_min, yr_max = int(df["year"].min()), int(df["year"].max())
    st.markdown(
        f"<p style='color:#94A3B8;'>AI-powered used car valuation using real "
        f"CarDekho data ({yr_min}\u2013{yr_max}).</p>",
        unsafe_allow_html=True,
    )

    kpi_html = f"""
    <div class="kpi-row">
      <div class="kpi-box">
        <div class="kpi-icon">\U0001f698</div>
        <div class="kpi-val">{len(df):,}</div>
        <div class="kpi-lbl">Total Records</div>
      </div>
      <div class="kpi-box">
        <div class="kpi-icon">\U0001f4b0</div>
        <div class="kpi-val">{fmt_inr(df['selling_price'].mean())}</div>
        <div class="kpi-lbl">Avg Selling Price</div>
      </div>
      <div class="kpi-box">
        <div class="kpi-icon">\U0001f3f7</div>
        <div class="kpi-val">{df['brand'].nunique()}</div>
        <div class="kpi-lbl">Car Brands</div>
      </div>
      <div class="kpi-box">
        <div class="kpi-icon">\U0001f6e3</div>
        <div class="kpi-val">{df['km_driven'].mean():,.0f}</div>
        <div class="kpi-lbl">Avg KM Driven</div>
      </div>
      <div class="kpi-box">
        <div class="kpi-icon">\U0001f4ca</div>
        <div class="kpi-val">{fmt_inr(df['selling_price'].median())}</div>
        <div class="kpi-lbl">Median Price</div>
      </div>
    </div>
    """
    st.markdown(kpi_html, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="sec-hdr">Brand-wise Average Price (Top 15)</div>',
                    unsafe_allow_html=True)
        top15 = (df.groupby("brand")["selling_price"]
                 .mean().sort_values(ascending=False).head(15).reset_index())
        fig = px.bar(top15, x="selling_price", y="brand", orientation="h",
                     color="selling_price",
                     color_continuous_scale=["#1E3A5F", "#2563EB", "#38BDF8"],
                     labels={"selling_price": "Avg Price (\u20b9)", "brand": "Brand"})
        fig.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False,
                          yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="sec-hdr">Fuel Type Distribution</div>',
                    unsafe_allow_html=True)
        fc = df["fuel"].value_counts().reset_index()
        fc.columns = ["fuel", "count"]
        fig2 = px.pie(fc, values="count", names="fuel", hole=0.4,
                      color_discrete_sequence=["#2563EB","#38BDF8","#22C55E","#F59E0B"])
        fig2.update_layout(**PLOTLY_LAYOUT)
        fig2.update_traces(textposition="outside")
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<div class="sec-hdr">Transmission Distribution</div>',
                    unsafe_allow_html=True)
        tc = df["transmission"].value_counts().reset_index()
        tc.columns = ["transmission", "count"]
        fig3 = px.bar(tc, x="transmission", y="count", color="transmission",
                      color_discrete_map={"Manual": "#2563EB", "Automatic": "#38BDF8"},
                      labels={"count": "Vehicles", "transmission": ""})
        fig3.update_layout(**PLOTLY_LAYOUT, showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.markdown('<div class="sec-hdr">Median Price by Year</div>',
                    unsafe_allow_html=True)
        yp = df.groupby("year")["selling_price"].median().reset_index()
        fig4 = px.line(yp, x="year", y="selling_price", markers=True,
                       labels={"selling_price": "Median Price (\u20b9)", "year": "Year"},
                       color_discrete_sequence=["#38BDF8"])
        fig4.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown(
        "<div style='background:#1E293B;border:1px solid #2563EB;border-radius:12px;"
        "padding:16px;text-align:center;margin-top:10px;'>"
        "<span style='font-size:1rem;color:#F8FAFC;font-weight:600;'>"
        "Ready to value your vehicle?</span><br>"
        "<span style='color:#94A3B8;font-size:0.86rem;'>Use "
        "<b style='color:#38BDF8;'>Price Prediction</b> in the sidebar.</span></div>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────
# PAGE 2 – PRICE PREDICTION
# ─────────────────────────────────────────────────────────────
def page_predict(df: pd.DataFrame, artifact):
    st.markdown(
        "<h1 style='color:#F8FAFC;font-size:1.9rem;font-weight:800;'>"
        "\U0001f52e Price Prediction "
        "<span style='color:#38BDF8;font-size:0.95rem;font-weight:400;'>"
        "Vehicle Valuation</span></h1>",
        unsafe_allow_html=True,
    )

    if artifact is None:
        st.error("Trained model not found. Run `python train_model.py` first.")
        return

    best_pipeline = artifact["best_pipeline"]
    best_name     = artifact["best_model_name"]
    feature_cols  = artifact["feature_cols"]
    skl_ver       = artifact.get("sklearn_version", "unknown")

    yr_min = int(df["year"].min())
    yr_max = int(df["year"].max())

    st.markdown(
        f"<span class='badge'>Model: {best_name}</span> "
        f"<span class='badge'>sklearn {skl_ver}</span> "
        f"<span class='badge-warn'>\u26a0\ufe0f Data: {yr_min}\u2013{yr_max}</span>",
        unsafe_allow_html=True,
    )

    bm_map, mvm_map = build_lookup_maps(df)
    brands = sorted(bm_map.keys())

    # ── Session state init
    def ss(key, default):
        if key not in st.session_state:
            st.session_state[key] = default

    ss("pred_brand",   brands[0])
    ss("pred_model",   bm_map[brands[0]][0])
    key0 = (brands[0], bm_map[brands[0]][0])
    ss("pred_variant", mvm_map.get(key0, [""])[0])
    ss("pred_result",  None)

    # ── STEP 1 – Brand (outside form)
    st.markdown('<div class="sec-hdr">Step 1: Select Vehicle</div>',
                unsafe_allow_html=True)
    col_b, col_m, col_v = st.columns(3)

    with col_b:
        cur_brand = st.session_state["pred_brand"]
        sel_brand = st.selectbox(
            "\U0001f3f7 Car Brand", brands,
            index=brands.index(cur_brand) if cur_brand in brands else 0,
            key="sb_brand",
        )
        if sel_brand != st.session_state["pred_brand"]:
            st.session_state["pred_brand"]   = sel_brand
            st.session_state["pred_model"]   = bm_map[sel_brand][0]
            first_model = bm_map[sel_brand][0]
            first_var   = mvm_map.get((sel_brand, first_model), [""])[0]
            st.session_state["pred_variant"] = first_var
            st.session_state["pred_result"]  = None
            st.rerun()

    # ── STEP 2 – Model family (outside form)
    cur_brand   = st.session_state["pred_brand"]
    avail_models = bm_map.get(cur_brand, ["Unknown"])

    with col_m:
        cur_model = st.session_state["pred_model"]
        sel_model = st.selectbox(
            "\U0001f697 Model Family", avail_models,
            index=avail_models.index(cur_model) if cur_model in avail_models else 0,
            key="sb_model",
        )
        if sel_model != st.session_state["pred_model"]:
            st.session_state["pred_model"]   = sel_model
            first_var = mvm_map.get((cur_brand, sel_model), [""])[0]
            st.session_state["pred_variant"] = first_var
            st.session_state["pred_result"]  = None
            st.rerun()

    # ── STEP 3 – Variant (outside form)
    cur_model    = st.session_state["pred_model"]
    avail_vars   = mvm_map.get((cur_brand, cur_model), ["Unknown"])

    with col_v:
        cur_var = st.session_state["pred_variant"]
        sel_var = st.selectbox(
            "\U0001f9fe Variant", avail_vars,
            index=avail_vars.index(cur_var) if cur_var in avail_vars else 0,
            key="sb_variant",
        )
        if sel_var != st.session_state["pred_variant"]:
            st.session_state["pred_variant"] = sel_var
            st.session_state["pred_result"]  = None
            st.rerun()

    cur_var = st.session_state["pred_variant"]

    # ── Auto-fill from dataset for this exact brand+variant
    specs = get_vehicle_specs(df, cur_brand, cur_var)
    rec_count = specs.get("record_count", 0)
    if rec_count > 0:
        st.markdown(
            f"<div class='autofill-box'>"
            f"\u2139\ufe0f Specifications auto-filled from "
            f"<b>{rec_count}</b> matching records "
            f"({cur_brand} {cur_var}). Adjust as needed.</div>",
            unsafe_allow_html=True,
        )
        if rec_count < 3:
            st.warning(
                f"Only {rec_count} historical record(s) for this variant. "
                "Prediction accuracy may be lower."
            )

    # ── STEP 4 – Remaining specs (inside form)
    st.markdown('<div class="sec-hdr">Step 2: Vehicle Specifications</div>',
                unsafe_allow_html=True)

    with st.form("predict_form", clear_on_submit=False):
        c1, c2, c3 = st.columns(3)

        # Year
        v_yr_min = specs.get("year_min", yr_min)
        v_yr_max = specs.get("year_max", yr_max)
        def_year = v_yr_max

        with c1:
            year = st.slider(
                "\U0001f4c5 Year", yr_min, yr_max, def_year,
                help=f"This variant: {v_yr_min}\u2013{v_yr_max}. Dataset: {yr_min}\u2013{yr_max}."
            )
            km_driven = st.number_input(
                "\U0001f6e3 KM Driven", min_value=0, max_value=1_000_000,
                value=50_000, step=1_000
            )

        with c2:
            # Restrict fuel/transmission to compatible options for this variant
            fuel_opts  = specs.get("fuel_options",  sorted(df["fuel"].unique().tolist()))
            trans_opts = specs.get("trans_options", sorted(df["transmission"].unique().tolist()))
            def_fuel  = specs.get("fuel",  fuel_opts[0])
            def_trans = specs.get("transmission", trans_opts[0])

            fuel = st.selectbox(
                "\u26fd Fuel Type", fuel_opts,
                index=fuel_opts.index(def_fuel) if def_fuel in fuel_opts else 0
            )
            transmission = st.selectbox(
                "\u2699\ufe0f Transmission", trans_opts,
                index=trans_opts.index(def_trans) if def_trans in trans_opts else 0
            )
            seller_opts = sorted(df["seller_type"].unique().tolist())
            def_seller  = specs.get("seller_type", seller_opts[0])
            seller_type = st.selectbox(
                "\U0001f3ea Seller Type", seller_opts,
                index=seller_opts.index(def_seller) if def_seller in seller_opts else 0
            )
            owner_opts = ["First Owner", "Second Owner", "Third Owner",
                          "Fourth & Above Owner", "Test Drive Car"]
            owner = st.selectbox("\U0001f464 Ownership", owner_opts)

        with c3:
            # Mileage unit label depends on fuel type
            cng_lpg_fuels = {"CNG", "LPG"}
            mil_unit = "km/kg" if fuel in cng_lpg_fuels else "kmpl"
            mileage = st.number_input(
                f"\U0001f50b Mileage ({mil_unit})",
                min_value=1.0, max_value=50.0,
                value=float(specs.get("mileage", 18.0)),
                step=0.1, format="%.1f"
            )
            engine = st.number_input(
                "\U0001f527 Engine (CC)",
                min_value=500, max_value=6_000,
                value=int(specs.get("engine", 1200)), step=50
            )
            max_power = st.number_input(
                "\u26a1 Max Power (bhp)",
                min_value=20.0, max_value=600.0,
                value=float(specs.get("max_power", 85.0)),
                step=1.0, format="%.1f"
            )
            seat_opts  = specs.get("seats_options", [2, 4, 5, 6, 7, 8, 9, 10])
            def_seats  = specs.get("seats", 5)
            seats = st.selectbox(
                "\U0001f4ba Seating Capacity", seat_opts,
                index=seat_opts.index(def_seats) if def_seats in seat_opts else 0
            )

        btn_col1, btn_col2 = st.columns([3, 1])
        with btn_col1:
            submitted = st.form_submit_button(
                "\U0001f52e  PREDICT PRICE", use_container_width=True
            )
        with btn_col2:
            reset = st.form_submit_button("\U0001f504 Reset", use_container_width=True)

    # ── Reset
    if reset:
        for k in ["pred_brand", "pred_model", "pred_variant", "pred_result"]:
            st.session_state.pop(k, None)
        st.rerun()

    # ── Predict
    if submitted:
        errors = []
        if km_driven < 0:
            errors.append("Kilometres driven cannot be negative.")
        if mileage <= 0:
            errors.append("Mileage must be > 0.")
        if engine <= 0:
            errors.append("Engine CC must be > 0.")
        if max_power <= 0:
            errors.append("Max power must be > 0.")

        if errors:
            for e in errors:
                st.error(f"\u274c {e}")
        else:
            with st.spinner("Calculating estimated price\u2026"):
                input_row = {
                    "brand":        cur_brand,
                    "variant":      cur_var,
                    "year":         year,
                    "km_driven":    km_driven,
                    "fuel":         fuel,
                    "seller_type":  seller_type,
                    "transmission": transmission,
                    "owner":        owner,
                    "mileage":      float(mileage),
                    "engine":       float(engine),
                    "max_power":    float(max_power),
                    "seats":        int(seats),
                }
                try:
                    inp = pd.DataFrame([input_row])[feature_cols]
                    pred = max(best_pipeline.predict(inp)[0], 0)
                    st.session_state["pred_result"] = {
                        "price": pred,
                        "brand": cur_brand,
                        "variant": cur_var,
                        "year": year, "fuel": fuel,
                        "transmission": transmission,
                        "km_driven": km_driven,
                    }
                except Exception as ex:
                    st.error(f"Prediction failed: {ex}")

    # ── Display result
    r = st.session_state.get("pred_result")
    if r:
        p = r["price"]
        st.markdown(
            f"""
            <div class="pred-card">
              <div style="color:#94A3B8;font-size:0.85rem;margin-bottom:8px;">
                Estimated Resale Value
              </div>
              <div class="pred-price">{fmt_inr(p)}</div>
              <div class="pred-lakh">&asymp; {to_lakhs(p)}</div>
              <div style="margin-top:12px;color:#94A3B8;font-size:0.82rem;">
                <b style="color:#F8FAFC;">{r['brand']} {r['variant']}</b>
                &nbsp;|&nbsp; {r['year']}
                &nbsp;|&nbsp; {r['fuel']}
                &nbsp;|&nbsp; {r['transmission']}
                &nbsp;|&nbsp; {r['km_driven']:,} km
              </div>
              <div class="pred-note">
                &#9888; AI estimate based on historical data ({yr_min}\u2013{yr_max}).
                Not a live market valuation.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Similar vehicles from dataset
        st.markdown('<div class="sec-hdr">Similar Vehicles in Dataset</div>',
                    unsafe_allow_html=True)
        similar = df[
            (df["brand"]   == r["brand"]) &
            (df["variant"] == r["variant"]) &
            (df["fuel"]    == r["fuel"]) &
            (df["transmission"] == r["transmission"])
        ][["name","year","km_driven","selling_price","mileage","engine","max_power"]].copy()
        similar = similar.sort_values("year", ascending=False).head(8)

        # Fallback: same brand+variant regardless of fuel/transmission
        if similar.empty:
            similar = df[
                (df["brand"]   == r["brand"]) &
                (df["variant"] == r["variant"])
            ][["name","year","km_driven","selling_price","mileage","engine","max_power"]].copy()
            similar = similar.sort_values("year", ascending=False).head(8)
            if not similar.empty:
                st.caption("Showing all fuel/transmission variants of this model.")

        if similar.empty:
            st.info("No similar vehicles found in the dataset.")
        else:
            disp = similar.rename(columns={
                "name": "Vehicle", "year": "Year", "km_driven": "KM Driven",
                "selling_price": "Price (\u20b9)", "mileage": "Mileage",
                "engine": "Engine (CC)", "max_power": "Power (bhp)",
            })
            disp["Price (\u20b9)"] = disp["Price (\u20b9)"].apply(
                lambda x: f"\u20b9{x:,.0f}"
            )
            st.dataframe(disp.reset_index(drop=True),
                         use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────
# PAGE 3 – MARKET ANALYTICS
# ─────────────────────────────────────────────────────────────
def page_analytics(df: pd.DataFrame):
    st.markdown(
        "<h1 style='color:#F8FAFC;font-size:1.9rem;font-weight:800;'>"
        "\U0001f4ca Market Analytics "
        "<span style='color:#38BDF8;font-size:0.95rem;font-weight:400;'>"
        "Interactive Dashboard</span></h1>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sec-hdr">Filters</div>', unsafe_allow_html=True)
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        sel_brand = st.selectbox("Brand", ["All"] + sorted(df["brand"].unique()), key="ana_b")
    with fc2:
        sel_fuel  = st.selectbox("Fuel",  ["All"] + sorted(df["fuel"].unique()),  key="ana_f")
    with fc3:
        sel_trans = st.selectbox("Transmission", ["All"] + sorted(df["transmission"].unique()), key="ana_t")

    fdf = df.copy()
    if sel_brand != "All": fdf = fdf[fdf["brand"]        == sel_brand]
    if sel_fuel  != "All": fdf = fdf[fdf["fuel"]          == sel_fuel]
    if sel_trans != "All": fdf = fdf[fdf["transmission"]  == sel_trans]

    st.markdown(f"<span class='badge'>Showing {len(fdf):,} vehicles</span>",
                unsafe_allow_html=True)

    if fdf.empty:
        st.warning("No data matches the selected filters.")
        return

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="sec-hdr">Price Distribution</div>', unsafe_allow_html=True)
        fig = px.histogram(fdf, x="selling_price", nbins=50,
                           color_discrete_sequence=["#2563EB"],
                           labels={"selling_price": "Price (\u20b9)"})
        fig.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="sec-hdr">Price vs Year</div>', unsafe_allow_html=True)
        samp = fdf.sample(min(len(fdf), 2000), random_state=42)
        fig2 = px.scatter(samp, x="year", y="selling_price", color="fuel",
                          color_discrete_sequence=["#2563EB","#38BDF8","#22C55E","#F59E0B"],
                          labels={"selling_price": "Price (\u20b9)", "year": "Year"},
                          opacity=0.6)
        fig2.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<div class="sec-hdr">Price vs KM Driven</div>', unsafe_allow_html=True)
        samp2 = fdf.sample(min(len(fdf), 2000), random_state=42)
        fig3 = px.scatter(samp2, x="km_driven", y="selling_price",
                          color="transmission",
                          color_discrete_map={"Manual":"#2563EB","Automatic":"#38BDF8"},
                          labels={"selling_price":"Price (\u20b9)","km_driven":"KM Driven"},
                          opacity=0.6)
        fig3.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.markdown('<div class="sec-hdr">Brand Price Comparison (Top 10)</div>',
                    unsafe_allow_html=True)
        top10 = (fdf.groupby("brand")["selling_price"]
                 .agg(["median","mean"]).sort_values("median",ascending=False)
                 .head(10).reset_index())
        fig4 = go.Figure()
        fig4.add_trace(go.Bar(x=top10["brand"], y=top10["median"],
                              name="Median", marker_color="#2563EB"))
        fig4.add_trace(go.Bar(x=top10["brand"], y=top10["mean"],
                              name="Mean",   marker_color="#38BDF8"))
        fig4.update_layout(**PLOTLY_LAYOUT, barmode="group",
                           xaxis_tickangle=-30, legend=dict(bgcolor="#1E293B"),
                           yaxis_title="Price (\u20b9)")
        st.plotly_chart(fig4, use_container_width=True)

    col5, col6 = st.columns(2)
    with col5:
        st.markdown('<div class="sec-hdr">Fuel Type – Median Price</div>',
                    unsafe_allow_html=True)
        fp = fdf.groupby("fuel")["selling_price"].median().reset_index()
        fig5 = px.bar(fp, x="fuel", y="selling_price", color="fuel",
                      color_discrete_sequence=["#2563EB","#38BDF8","#22C55E","#F59E0B"],
                      labels={"selling_price":"Median Price (\u20b9)","fuel":""})
        fig5.update_layout(**PLOTLY_LAYOUT, showlegend=False)
        st.plotly_chart(fig5, use_container_width=True)

    with col6:
        st.markdown('<div class="sec-hdr">Manual vs Automatic</div>',
                    unsafe_allow_html=True)
        tp = fdf.groupby("transmission")["selling_price"].median().reset_index()
        fig6 = px.bar(tp, x="transmission", y="selling_price", color="transmission",
                      color_discrete_map={"Manual":"#2563EB","Automatic":"#38BDF8"},
                      labels={"selling_price":"Median Price (\u20b9)","transmission":""})
        fig6.update_layout(**PLOTLY_LAYOUT, showlegend=False)
        st.plotly_chart(fig6, use_container_width=True)

    # Dataset explorer – literal string search (regex-safe)
    st.markdown('<div class="sec-hdr">Dataset Explorer</div>', unsafe_allow_html=True)
    search = st.text_input("\U0001f50d Search vehicle name (literal match)", "")
    view = fdf.copy()
    if search:
        # Use literal fixed-string search to avoid regex errors
        view = view[view["name"].str.contains(search, case=False, na=False, regex=False)]

    show_cols = ["name","brand","model","year","km_driven","fuel",
                 "transmission","owner","selling_price","mileage","engine"]
    st.dataframe(
        view[show_cols]
        .sort_values("selling_price", ascending=False)
        .rename(columns={
            "name":"Vehicle","brand":"Brand","model":"Model",
            "year":"Year","km_driven":"KM Driven","fuel":"Fuel",
            "transmission":"Transmission","owner":"Owner",
            "selling_price":"Price (\u20b9)","mileage":"Mileage",
            "engine":"Engine (CC)",
        })
        .reset_index(drop=True),
        use_container_width=True, hide_index=True, height=380,
    )


# ─────────────────────────────────────────────────────────────
# PAGE 4 – MODEL PERFORMANCE
# ─────────────────────────────────────────────────────────────
def page_model(df: pd.DataFrame, artifact, metrics, test_preds):
    st.markdown(
        "<h1 style='color:#F8FAFC;font-size:1.9rem;font-weight:800;'>"
        "\U0001f916 Model Performance "
        "<span style='color:#38BDF8;font-size:0.95rem;font-weight:400;'>"
        "ML Evaluation</span></h1>",
        unsafe_allow_html=True,
    )

    if metrics is None or artifact is None:
        st.error("Model not found. Run `python train_model.py` first.")
        return

    results   = metrics["results"]
    best_name = metrics["best_model"]
    fi        = metrics.get("feature_importance", {})
    skl_ver   = metrics.get("sklearn_version", "unknown")
    note      = metrics.get("train_note", "")

    st.markdown(
        f"<span class='badge'>sklearn {skl_ver}</span> "
        f"<span class='badge'>{note}</span>",
        unsafe_allow_html=True,
    )

    # Metric explanations
    st.markdown('<div class="sec-hdr">Evaluation Metrics</div>', unsafe_allow_html=True)
    ec1, ec2, ec3 = st.columns(3)
    for col, name, desc in [
        (ec1, "R\u00b2 Score",
         "Fraction of price variance the model explains. 1.0 = perfect."),
        (ec2, "MAE",
         "Average rupee error between predicted and actual price."),
        (ec3, "RMSE",
         "Like MAE but penalises large errors more heavily."),
    ]:
        with col:
            st.markdown(
                f"<div class='metric-card'>"
                f"<div class='metric-name'>{name}</div>"
                f"<div class='metric-sub'>{desc}</div></div>",
                unsafe_allow_html=True,
            )

    # Model results cards
    st.markdown('<div class="sec-hdr">Results on Grouped Held-Out Test Set</div>',
                unsafe_allow_html=True)
    mc1, mc2 = st.columns(2)
    card_cols = [mc1, mc2]
    for i, (mname, res) in enumerate(results.items()):
        is_best = mname == best_name
        badge   = " \U0001f3c6 Best" if is_best else ""
        cls     = "metric-card best" if is_best else "metric-card"
        cv_note = (f"<div style='color:#94A3B8;font-size:0.72rem;margin-top:4px;'>"
                   f"GroupKFold CV R\u00b2: {res.get('cv_r2','N/A')}</div>")
        with card_cols[i % 2]:
            st.markdown(
                f"<div class='{cls}'>"
                f"<div class='metric-name'>{mname}{badge}</div>"
                f"<div style='margin-top:8px;'>"
                f"<span class='metric-val'>{res['r2']:.4f}</span> "
                f"<span class='metric-sub'>R\u00b2</span></div>"
                f"<div style='margin-top:4px;color:#94A3B8;'>"
                f"MAE: \u20b9{res['mae']:,.0f} &nbsp;|&nbsp; "
                f"RMSE: \u20b9{res['rmse']:,.0f}</div>"
                f"{cv_note}</div>",
                unsafe_allow_html=True,
            )

    # Model comparison charts
    st.markdown('<div class="sec-hdr">Model Comparison</div>', unsafe_allow_html=True)
    cdf = pd.DataFrame([
        {"Model": k, "R2": v["r2"], "MAE": v["mae"], "RMSE": v["rmse"]}
        for k, v in results.items()
    ])
    cc1, cc2 = st.columns(2)
    with cc1:
        fig_r2 = px.bar(cdf, x="Model", y="R2", color="Model",
                        color_discrete_sequence=["#2563EB","#38BDF8"],
                        title="R\u00b2 Score (higher = better)")
        fig_r2.update_layout(**PLOTLY_LAYOUT, showlegend=False)
        fig_r2.update_yaxes(range=[0, 1])
        st.plotly_chart(fig_r2, use_container_width=True)
    with cc2:
        fig_mae = px.bar(cdf, x="Model", y="MAE", color="Model",
                         color_discrete_sequence=["#2563EB","#38BDF8"],
                         title="MAE \u20b9 (lower = better)")
        fig_mae.update_layout(**PLOTLY_LAYOUT, showlegend=False)
        st.plotly_chart(fig_mae, use_container_width=True)

    # Actual vs Predicted (held-out test only)
    st.markdown(
        '<div class="sec-hdr">Actual vs Predicted (Grouped Held-Out Test Set)</div>',
        unsafe_allow_html=True,
    )
    if test_preds is not None and not test_preds.empty:
        fig_sc = px.scatter(
            test_preds, x="actual", y="predicted", opacity=0.5,
            color_discrete_sequence=["#2563EB"],
            labels={"actual": "Actual (\u20b9)", "predicted": "Predicted (\u20b9)"},
            title=f"{best_name} \u2013 {len(test_preds):,} test samples",
        )
        mx = max(test_preds["actual"].max(), test_preds["predicted"].max())
        fig_sc.add_trace(go.Scatter(
            x=[0, mx], y=[0, mx], mode="lines",
            line=dict(color="#22C55E", dash="dash", width=1.5),
            name="Perfect",
        ))
        fig_sc.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig_sc, use_container_width=True)
    else:
        st.info("Re-run `python train_model.py` to generate test predictions.")

    # Feature importance
    if fi:
        st.markdown(
            '<div class="sec-hdr">Top Feature Importances (Random Forest)</div>',
            unsafe_allow_html=True,
        )
        fi_df = (pd.DataFrame(list(fi.items()), columns=["Feature", "Importance"])
                 .sort_values("Importance", ascending=True).tail(15))
        fig_fi = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                        color="Importance",
                        color_continuous_scale=["#1E3A5F","#2563EB","#38BDF8"])
        fig_fi.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False)
        st.plotly_chart(fig_fi, use_container_width=True)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    with st.spinner("Loading AutoValue AI\u2026"):
        df         = load_data()
        artifact   = load_model()
        metrics    = load_metrics()
        test_preds = load_test_predictions()

    render_sidebar(df)
    page = st.session_state.get("page", "dashboard")

    if page == "dashboard":
        page_dashboard(df)
    elif page == "predict":
        page_predict(df, artifact)
    elif page == "analytics":
        page_analytics(df)
    elif page == "model":
        page_model(df, artifact, metrics, test_preds)


if __name__ == "__main__":
    main()

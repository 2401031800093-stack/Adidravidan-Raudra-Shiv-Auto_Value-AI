"""
AutoValue AI – Shared Preprocessing Utilities  (v3)
====================================================
Used by both train_model.py and app.py for consistent
brand/variant extraction and feature engineering.

Three-level hierarchy:
  Brand  →  Model family  →  Variant (full name minus brand prefix)

The 'variant' column is used as the ML feature (not the 2-word 'model family').
This preserves all 1973 unique vehicle names while still grouping them under a
meaningful brand/model tree for the UI.
"""

import re
import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────
# BRAND EXTRACTION  (multi-word brands handled explicitly)
# ─────────────────────────────────────────────────────────────

def extract_brand(name: str) -> str:
    """Return canonical brand name from a full vehicle name string."""
    parts = str(name).strip().split()
    if not parts:
        return "Unknown"
    w0, w1 = parts[0], (parts[1] if len(parts) > 1 else "")
    if w0 == "Ashok" and w1 == "Leyland":
        return "Ashok Leyland"
    if w0 == "Land" and w1 == "Rover":
        return "Land Rover"
    return w0


# ─────────────────────────────────────────────────────────────
# MODEL FAMILY  (1-2 word grouping for the UI tree)
# ─────────────────────────────────────────────────────────────

def extract_model_family(name: str) -> str:
    """
    Return a 1-2 word model family for grouping in the UI.
    Example:
      'Maruti Swift Dzire VDI'          -> 'Swift Dzire'
      'BMW X1 sDrive20i Sport'          -> 'X1'
      'Ashok Leyland Stile LE'          -> 'Stile'
      'Land Rover Range Rover Evoque'   -> 'Range Rover'
      'Ambassador CLASSIC 1500 DSL AC'  -> 'CLASSIC'
    """
    parts = str(name).strip().split()
    if not parts:
        return "Unknown"
    w0, w1 = parts[0], (parts[1] if len(parts) > 1 else "")

    if (w0 == "Ashok" and w1 == "Leyland") or (w0 == "Land" and w1 == "Rover"):
        remainder = parts[2:]
    else:
        remainder = parts[1:]

    if not remainder:
        return "Unknown"

    # For brands with well-known multi-word model names keep 2 words;
    # otherwise just the first word (avoids over-splitting BMW X1 / X3 / X5)
    two_word_brands = {
        "Maruti", "Hyundai", "Honda", "Tata", "Mahindra",
        "Toyota", "Renault", "Ford", "Land Rover",
    }
    brand = extract_brand(name)
    if brand in two_word_brands and len(remainder) >= 2:
        return " ".join(remainder[:2])
    return remainder[0]


# ─────────────────────────────────────────────────────────────
# VARIANT  (full name minus the brand prefix – used as ML feature)
# ─────────────────────────────────────────────────────────────

def extract_variant(name: str) -> str:
    """
    Return the full variant string (everything after the brand prefix).
    Example:
      'Maruti Swift Dzire VDI'          -> 'Swift Dzire VDI'
      'BMW X1 sDrive20i Sport'          -> 'X1 sDrive20i Sport'
      'Ashok Leyland Stile LE'          -> 'Stile LE'
      'Land Rover Range Rover Evoque'   -> 'Range Rover Evoque'
    """
    parts = str(name).strip().split()
    if not parts:
        return "Unknown"
    w0, w1 = parts[0], (parts[1] if len(parts) > 1 else "")
    if (w0 == "Ashok" and w1 == "Leyland") or (w0 == "Land" and w1 == "Rover"):
        remainder = parts[2:]
    else:
        remainder = parts[1:]
    return " ".join(remainder) if remainder else "Unknown"


# ─────────────────────────────────────────────────────────────
# NUMERIC FIELD PARSERS
# ─────────────────────────────────────────────────────────────

def parse_mileage(val) -> float:
    if pd.isna(val):
        return np.nan
    m = re.search(r"[\d.]+", str(val))
    if not m:
        return np.nan
    num = float(m.group())
    return num if num > 0 else np.nan


def parse_engine(val) -> float:
    if pd.isna(val):
        return np.nan
    m = re.search(r"[\d.]+", str(val))
    return float(m.group()) if m else np.nan


def parse_power(val) -> float:
    if pd.isna(val):
        return np.nan
    m = re.search(r"[\d.]+", str(val))
    return float(m.group()) if m else np.nan


# ─────────────────────────────────────────────────────────────
# FULL CLEANING FUNCTION
# ─────────────────────────────────────────────────────────────

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all cleaning steps to a raw CarDekho dataframe."""
    df = df.copy()
    df.drop_duplicates(inplace=True)
    df.drop(columns=["torque"], inplace=True, errors="ignore")

    df["mileage"]   = df["mileage"].apply(parse_mileage)
    df["engine"]    = df["engine"].apply(parse_engine)
    df["max_power"] = df["max_power"].apply(parse_power)

    df = df[df["selling_price"] > 0]
    df = df[df["mileage"].notna()   & (df["mileage"]   > 0)]
    df = df[df["engine"].notna()    & (df["engine"]    > 0)]
    df = df[df["max_power"].notna() & (df["max_power"] > 0)]
    df = df[df["seats"].notna()]

    df["brand"]   = df["name"].apply(extract_brand)
    df["model"]   = df["name"].apply(extract_model_family)
    df["variant"] = df["name"].apply(extract_variant)
    df["seats"]   = df["seats"].astype(int)

    df.reset_index(drop=True, inplace=True)
    return df


# ─────────────────────────────────────────────────────────────
# UI LOOKUP HELPERS
# ─────────────────────────────────────────────────────────────

def get_brand_model_map(df: pd.DataFrame) -> dict:
    """Return {brand: sorted list of model families}."""
    result = {}
    for brand, group in df.groupby("brand"):
        result[brand] = sorted(group["model"].unique().tolist())
    return result


def get_model_variant_map(df: pd.DataFrame) -> dict:
    """Return {(brand, model): sorted list of full variant strings}."""
    result = {}
    for (brand, model), group in df.groupby(["brand", "model"]):
        result[(brand, model)] = sorted(group["variant"].unique().tolist())
    return result


def get_vehicle_specs(df: pd.DataFrame, brand: str, variant: str) -> dict:
    """
    Return specs for a specific brand+variant from the dataset.
    Uses the actual matching records – no cross-variant mixing.
    Returns {} if no match.
    """
    sub = df[(df["brand"] == brand) & (df["variant"] == variant)]
    if sub.empty:
        return {}

    fuel_mode        = sub["fuel"].mode()
    trans_mode       = sub["transmission"].mode()
    seller_mode      = sub["seller_type"].mode()
    fuel         = fuel_mode.iloc[0]         if not fuel_mode.empty         else None
    transmission = trans_mode.iloc[0]        if not trans_mode.empty        else None
    seller_type  = seller_mode.iloc[0]       if not seller_mode.empty       else None

    return {
        "fuel":          fuel,
        "transmission":  transmission,
        "seller_type":   seller_type,
        "mileage":       round(float(sub["mileage"].median()), 1),
        "engine":        int(sub["engine"].median()),
        "max_power":     round(float(sub["max_power"].median()), 1),
        "seats":         int(sub["seats"].mode().iloc[0]),
        "year_min":      int(sub["year"].min()),
        "year_max":      int(sub["year"].max()),
        "record_count":  len(sub),
        # compatible options for this variant
        "fuel_options":        sorted(sub["fuel"].unique().tolist()),
        "trans_options":       sorted(sub["transmission"].unique().tolist()),
        "engine_options":      sorted(sub["engine"].unique().tolist()),
        "seats_options":       sorted(sub["seats"].unique().tolist()),
    }

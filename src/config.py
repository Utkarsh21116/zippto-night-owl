"""Centralized paths, verified constants, cost-sheet loader, and visual theme."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

# ── Project paths ──────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "Data"
PROCESSED_DIR = ROOT_DIR / "Data" / "processed"  # Matches exact 'Data' dir casing for Linux/Streamlit Cloud
OUTPUTS_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORT_DIR = ROOT_DIR / "report"

# Ensure generated directories exist when modules import config
for _d in (PROCESSED_DIR, OUTPUTS_DIR, FIGURES_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ── Canonical raw file paths ───────────────────────────────────────────────────
RAW_ORDERS = RAW_DIR / "orders.csv"
RAW_CUSTOMERS = RAW_DIR / "customers.csv"
RAW_STORES = RAW_DIR / "stores.csv"
RAW_RIDERS = RAW_DIR / "riders.csv"
RAW_EXPERIMENT = RAW_DIR / "experiment_assignment.csv"
RAW_COST_SHEET = RAW_DIR / "cost_sheet.json"
RAW_COST_RIDER = RAW_DIR / "cost_rider_by_hour.csv"

# ── Verified processed Parquet paths ───────────────────────────────────────────
ORDERS_CLEAN_PATH = PROCESSED_DIR / "orders_clean.parquet"
ORDERS_EXCLUDED_PATH = PROCESSED_DIR / "orders_excluded_audit.parquet"
REFUNDS_CLEAN_PATH = PROCESSED_DIR / "refunds_clean.parquet"
USERS_EXPERIMENT_PATH = PROCESSED_DIR / "users_experiment.parquet"
STORE_NIGHTS_PATH = PROCESSED_DIR / "store_nights.parquet"
ORDER_ECONOMICS_PATH = PROCESSED_DIR / "order_economics.parquet"

# ── Business & calendar definitions (Asia/Kolkata) ─────────────────────────────
TIMEZONE = "Asia/Kolkata"
START_DATE_IST = pd.Timestamp("2026-08-03 00:00:00", tz=TIMEZONE)
LAUNCH_TS_IST = pd.Timestamp("2026-09-28 00:00:00", tz=TIMEZONE)
END_OPERATING_DATE_IST = pd.Timestamp("2026-11-22").date()  # 16 exact weeks; Nov 23 holds late refunds only
NIGHT_HOURS = (0, 1, 2, 3)  # 00:00 <= local time < 04:00 IST
OPERATING_NIGHTS_COUNT = 56  # 2026-09-28 through 2026-11-22 inclusive (8 full weeks)
CANONICAL_CITIES = ("Bengaluru", "Mumbai", "Gurugram", "Hyderabad")
BOOTSTRAP_REPS = 5000
RANDOM_SEED = 42

# ── Documented raw-city spelling map (13 raw values -> 4 canonical cities) ────
CITY_MAP: dict[str, str] = {
    "BLR": "Bengaluru",
    "Bangalore": "Bengaluru",
    "Bengaluru": "Bengaluru",
    "bengaluru ": "Bengaluru",
    "Bombay": "Mumbai",
    "Mumbai": "Mumbai",
    "mumbai": "Mumbai",
    "Gurgaon": "Gurugram",
    "Gurugram": "Gurugram",
    "gurugram": "Gurugram",
    "Hyd": "Hyderabad",
    "Hyderabad": "Hyderabad",
    "hyderabad ": "Hyderabad",
}


def load_cost_sheet() -> dict:
    """Load cost parameters directly from Data/cost_sheet.json (single source of truth)."""
    with RAW_COST_SHEET.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return {
        "gross_margin_on_goods": float(data["gross_margin_on_goods"]),
        "packaging_cost_per_order": float(data["packaging_cost_per_order"]),
        "night_store_cost_per_store_per_night_inr": float(
            data["night_store_cost_per_store_per_night_inr"]
        ),
        "notes": str(data.get("notes", "")),
    }


def load_rider_cost_by_hour() -> pd.DataFrame:
    """Load hourly rider cost table directly from Data/cost_rider_by_hour.csv."""
    df = pd.read_csv(RAW_COST_RIDER)
    df["hour"] = df["hour"].astype(int)
    df["rider_cost_per_order"] = df["rider_cost_per_order"].astype(float)
    return df


def hour_band_from_hour(hour: int) -> str:
    """Group local IST hours into intuitive business hour bands."""
    if 0 <= hour <= 3:
        return "Night (00-04)"
    if 6 <= hour <= 11:
        return "Morning (06-12)"
    if 12 <= hour <= 16:
        return "Afternoon (12-17)"
    if 17 <= hour <= 21:
        return "Evening (17-22)"
    if 22 <= hour <= 23:
        return "Late Eve (22-24)"
    return f"Closed ({hour:02d})"


HOUR_BAND_ORDER = [
    "Night (00-04)",
    "Morning (06-12)",
    "Afternoon (12-17)",
    "Evening (17-22)",
    "Late Eve (22-24)",
]

# ── "Night Owl" editorial color palette (colorblind-safe) ─────────────────────
PALETTE = {
    "navy": "#0F172A",
    "slate": "#1E293B",
    "muted": "#64748B",
    "light_bg": "#F8FAFC",
    "border": "#E2E8F0",
    "amber": "#D97706",      # Night / highlight / free delivery
    "amber_soft": "#FDE68A",
    "teal": "#0D9488",       # Positive / profit / day / control
    "teal_soft": "#99F6E4",
    "crimson": "#BE123C",    # Loss / negative / risk
    "crimson_soft": "#FECDD3",
    "indigo": "#4F46E5",     # Secondary accent
    "blue": "#2563EB",
    "gold": "#CA8A04",
}

CITY_COLORS = {
    "Bengaluru": "#0D9488",
    "Mumbai": "#2563EB",
    "Gurugram": "#D97706",
    "Hyderabad": "#BE123C",
}

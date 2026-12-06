"""
live/aeroapi_predictor.py
Feature fusion, real Spark GBT scoring, and Live-vs-Historical evaluation for
FlightAware AeroAPI live flights.

Live rows are scored directly by the trained 90-tree depth-8 Spark MLlib GBT
PipelineModel (models/gbt_pipeline_v1) loaded in pure Python via spark_gbt_scorer.py,
paired with directional route means from models/lane_mean.parquet.
"""

from __future__ import annotations

import functools
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

if __package__:
    from .spark_gbt_scorer import load_gbt_model
else:
    from spark_gbt_scorer import load_gbt_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

FEATURE_COLS_14 = [
    "DepDelay",
    "Distance",
    "DepHourUTC",
    "ArrHourUTC",
    "DayOfWeek",
    "LaneMeanDelay",
    "DestWindSpeed",
    "DestVisibility",
    "DestTemp",
    "DestCeiling",
    "OriginWindSpeed",
    "OriginVisibility",
    "OriginCeiling",
    "OriginTemp",
]


@functools.lru_cache(maxsize=2)
def load_lane_means(parquet_path: Path | str | None = None) -> dict[tuple[str, str], float]:
    path = Path(parquet_path) if parquet_path is not None else (MODELS_DIR / "lane_mean.parquet")
    if not path.exists():
        return {}
    table = pq.read_table(path, columns=["Origin", "Dest", "LaneMeanDelay"])
    origins = table.column("Origin").to_pylist()
    dests = table.column("Dest").to_pylist()
    means = table.column("LaneMeanDelay").to_pylist()
    return {
        (str(orig).upper(), str(dst).upper()): float(val)
        for orig, dst, val in zip(origins, dests, means)
        if orig is not None and dst is not None and val is not None
    }


def _load_calibration_tables() -> dict:
    hub_df = pd.read_csv(MODELS_DIR / "error_by_hub.csv") if (MODELS_DIR / "error_by_hub.csv").exists() else pd.DataFrame()
    bucket_df = pd.read_csv(MODELS_DIR / "error_by_bucket.csv") if (MODELS_DIR / "error_by_bucket.csv").exists() else pd.DataFrame()
    metrics = {}
    if (MODELS_DIR / "training_metrics.json").exists():
        metrics = json.loads((MODELS_DIR / "training_metrics.json").read_text(encoding="utf-8"))

    hub_mean = dict(zip(hub_df["hub"], hub_df["mean_actual"])) if not hub_df.empty else {}
    overall_mean = float(hub_df["mean_actual"].mean()) if not hub_df.empty else -6.1

    return {
        "hub_df": hub_df,
        "bucket_df": bucket_df,
        "metrics": metrics,
        "hub_mean": hub_mean,
        "overall_mean": overall_mean,
    }


def _parse_utc_hour(iso_str: object, default_hour: float = 18.0) -> float:
    if not iso_str or not isinstance(iso_str, str):
        return default_hour
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00")).astimezone(timezone.utc)
        return float(dt.hour)
    except Exception:
        return default_hour


def _parse_spark_dow(iso_str: object) -> int:
    """Spark dayofweek convention: 1 = Sunday, 2 = Monday, ..., 7 = Saturday."""
    if isinstance(iso_str, str) and iso_str:
        try:
            dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00")).astimezone(timezone.utc)
            return (dt.weekday() + 1) % 7 + 1
        except Exception:
            pass
    now_utc = datetime.now(timezone.utc)
    return (now_utc.weekday() + 1) % 7 + 1


def enrich_and_score_live_flights(
    flights_df: pd.DataFrame,
    weather_df: pd.DataFrame | None = None,
    high_risk_threshold_min: float = 5.0,
) -> pd.DataFrame:
    if flights_df is None or flights_df.empty:
        return pd.DataFrame()

    cal = _load_calibration_tables()
    hub_mean = cal["hub_mean"]
    overall_mean = cal["overall_mean"]
    lane_means = load_lane_means()

    df = flights_df.copy()
    df["DepDelay"] = pd.to_numeric(df.get("dep_delay"), errors="coerce")
    df["Distance"] = pd.to_numeric(df.get("distance"), errors="coerce").fillna(800.0)
    df = df[df["DepDelay"].notna()].copy()
    if df.empty:
        return df

    df["DepHourUTC"] = df["wheels_off_utc"].map(lambda s: _parse_utc_hour(s, 18.0))
    df["ArrHourUTC"] = df["crs_arr_time_utc"].map(lambda s: _parse_utc_hour(s, 20.0))
    df["DayOfWeek"] = df["wheels_off_utc"].map(_parse_spark_dow).astype(int)

    w_map: dict[str, dict[str, float]] = {}
    if weather_df is not None and not weather_df.empty and "airport" in weather_df.columns:
        w_latest = weather_df.drop_duplicates("airport", keep="last")
        for _, w in w_latest.iterrows():
            code = str(w["airport"]).upper()
            wind_kmh = pd.to_numeric(w.get("wind_kmh"), errors="coerce")
            vis_m = pd.to_numeric(w.get("visibility_m"), errors="coerce")
            temp_c = pd.to_numeric(w.get("temp_c"), errors="coerce")
            ceil_m = pd.to_numeric(w.get("ceiling_m"), errors="coerce")
            w_map[code] = {
                "wind_ms": float(wind_kmh) / 3.6 if pd.notna(wind_kmh) else 3.5,
                "vis_m": float(vis_m) if pd.notna(vis_m) else 9000.0,
                "temp_c": float(temp_c) if pd.notna(temp_c) else 15.0,
                "ceil_m": float(ceil_m) if pd.notna(ceil_m) else 22000.0,
            }

    def _w_feat(airport_series: pd.Series, key: str, default: float) -> pd.Series:
        return airport_series.map(lambda a: w_map.get(str(a).upper(), {}).get(key, default)).astype(float)

    df["DestWindSpeed"] = _w_feat(df["dest"], "wind_ms", 3.5)
    df["DestVisibility"] = _w_feat(df["dest"], "vis_m", 9000.0)
    df["DestTemp"] = _w_feat(df["dest"], "temp_c", 15.0)
    df["DestCeiling"] = _w_feat(df["dest"], "ceil_m", 22000.0)

    df["OriginWindSpeed"] = _w_feat(df["origin"], "wind_ms", 3.5)
    df["OriginVisibility"] = _w_feat(df["origin"], "vis_m", 9000.0)
    df["OriginCeiling"] = _w_feat(df["origin"], "ceil_m", 22000.0)
    df["OriginTemp"] = _w_feat(df["origin"], "temp_c", 15.0)

    def _lookup_lane_mean(origin: object, dest: object) -> float:
        orig = str(origin).upper()
        dst = str(dest).upper()
        exact = lane_means.get((orig, dst))
        if exact is not None:
            return exact
        hub_vals = [hub_mean[c] for c in (orig, dst) if c in hub_mean]
        return float(np.mean(hub_vals)) if hub_vals else overall_mean

    df["LaneMeanDelay"] = [
        _lookup_lane_mean(orig, dst)
        for orig, dst in zip(df["origin"], df["dest"])
    ]

    df["pred_no_change"] = 0.0
    df["pred_lane_mean"] = df["LaneMeanDelay"]

    gbt_model = load_gbt_model()
    df["predicted_delta_delay"] = gbt_model.predict_df(df)
    df["predicted_arr_delay"] = df["DepDelay"] + df["predicted_delta_delay"]
    df["is_high_risk"] = df["predicted_delta_delay"] > float(high_risk_threshold_min)

    return df


def assign_delay_bucket(delta: float) -> str:
    """Same 5 actual delta_delay buckets as pipeline/04_error_analysis.py and models/error_by_bucket.csv."""
    if delta < -15.0:
        return "early >15 min"
    elif delta < -5.0:
        return "early 5-15 min"
    elif delta <= 5.0:
        return "within 5 min"
    elif delta <= 15.0:
        return "late 5-15 min"
    else:
        return "late >15 min"


def evaluate_live_vs_historical(scored_df: pd.DataFrame) -> dict:
    cal = _load_calibration_tables()
    hist_metrics = cal["metrics"]
    hist_hub_df = cal["hub_df"]
    hist_bucket_df = cal["bucket_df"]
    hist_val_count = int(hist_metrics.get("val_count", 3041312))
    hist_gbt_mae = float(hist_metrics.get("gbt_mae", 9.774))

    if scored_df is None or scored_df.empty:
        return {
            "has_live": False,
            "arrived_count": 0,
            "enroute_count": 0,
            "total_count": 0,
            "hist_val_count": hist_val_count,
            "hist_gbt_mae": hist_gbt_mae,
        }

    enroute_df = scored_df[scored_df["status_category"] == "enroute"].copy()
    arrived_df = scored_df[
        (scored_df["status_category"] == "arrived")
        & scored_df["actual_delta_delay"].notna()
        & scored_df["DepDelay"].notna()
    ].copy()

    if not arrived_df.empty:
        arrived_df["actual_delta_delay"] = pd.to_numeric(arrived_df["actual_delta_delay"], errors="coerce")
        arrived_df = arrived_df[arrived_df["actual_delta_delay"].abs() <= 180.0].copy()

    if arrived_df.empty:
        return {
            "has_live": False,
            "arrived_count": 0,
            "enroute_count": len(enroute_df),
            "total_count": len(scored_df),
            "hist_val_count": hist_val_count,
            "hist_gbt_mae": hist_gbt_mae,
        }

    err_gbt = arrived_df["predicted_delta_delay"] - arrived_df["actual_delta_delay"]
    err_lane = arrived_df["pred_lane_mean"] - arrived_df["actual_delta_delay"]
    err_zero = arrived_df["pred_no_change"] - arrived_df["actual_delta_delay"]

    live_gbt_mae = float(err_gbt.abs().mean())
    live_lane_mae = float(err_lane.abs().mean())
    live_zero_mae = float(err_zero.abs().mean())

    live_gbt_rmse = float(np.sqrt((err_gbt ** 2).mean()))
    live_lane_rmse = float(np.sqrt((err_lane ** 2).mean()))
    live_zero_rmse = float(np.sqrt((err_zero ** 2).mean()))

    hist_lane_mae = float(hist_metrics.get("b2_mae", 10.193))
    hist_zero_mae = float(hist_metrics.get("b1_mae", 12.042))

    hist_gbt_rmse = float(hist_metrics.get("gbt_rmse", 13.822))
    hist_lane_rmse = float(hist_metrics.get("b2_rmse", 14.614))
    hist_zero_rmse = float(hist_metrics.get("b1_rmse", 15.801))

    live_gain_vs_zero_pct = 100.0 * (live_zero_mae - live_gbt_mae) / max(live_zero_mae, 1e-6)
    hist_gain_vs_zero_pct = 100.0 * (hist_zero_mae - hist_gbt_mae) / max(hist_zero_mae, 1e-6)

    comparison_table = pd.DataFrame([
        {
            "Model": "Baseline 1: Predict 0 (No Change)",
            "Features": 0,
            "Live Today MAE (min)": round(live_zero_mae, 2),
            "2024 Historical MAE (min)": round(hist_zero_mae, 2),
            "Live Today RMSE (min)": round(live_zero_rmse, 2),
            "2024 Historical RMSE (min)": round(hist_zero_rmse, 2),
            "Live vs. No-Change": "0.0%",
            "2024 vs. No-Change": "0.0%",
        },
        {
            "Model": "Baseline 2: Historical Route Mean",
            "Features": 1,
            "Live Today MAE (min)": round(live_lane_mae, 2),
            "2024 Historical MAE (min)": round(hist_lane_mae, 2),
            "Live Today RMSE (min)": round(live_lane_rmse, 2),
            "2024 Historical RMSE (min)": round(hist_lane_rmse, 2),
            "Live vs. No-Change": f"{100.0 * (live_zero_mae - live_lane_mae) / max(live_zero_mae, 1e-6):+.1f}%",
            "2024 vs. No-Change": f"{100.0 * (hist_zero_mae - hist_lane_mae) / max(hist_zero_mae, 1e-6):+.1f}%",
        },
        {
            "Model": "Tuned Spark GBT (90 trees, depth 8)",
            "Features": 14,
            "Live Today MAE (min)": round(live_gbt_mae, 2),
            "2024 Historical MAE (min)": round(hist_gbt_mae, 2),
            "Live Today RMSE (min)": round(live_gbt_rmse, 2),
            "2024 Historical RMSE (min)": round(hist_gbt_rmse, 2),
            "Live vs. No-Change": f"{live_gain_vs_zero_pct:+.1f}%",
            "2024 vs. No-Change": f"{hist_gain_vs_zero_pct:+.1f}%",
        },
    ])

    arrived_df["bucket"] = arrived_df["actual_delta_delay"].map(assign_delay_bucket)
    bucket_rows = []
    bucket_order = ["early >15 min", "early 5-15 min", "within 5 min", "late 5-15 min", "late >15 min"]
    for b_name in bucket_order:
        sub = arrived_df[arrived_df["bucket"] == b_name]
        h_row = hist_bucket_df[hist_bucket_df["bucket"] == b_name] if not hist_bucket_df.empty else pd.DataFrame()
        h_gbt = float(h_row["mae_gbt"].iloc[0]) if not h_row.empty else np.nan
        h_zero = float(h_row["mae_no_change"].iloc[0]) if not h_row.empty else np.nan
        h_bias = float(h_row["bias_gbt"].iloc[0]) if not h_row.empty else np.nan
        if not sub.empty:
            b_err_gbt = sub["predicted_delta_delay"] - sub["actual_delta_delay"]
            b_err_zero = sub["pred_no_change"] - sub["actual_delta_delay"]
            bucket_rows.append({
                "bucket": b_name,
                "live_n": len(sub),
                "live_mae_gbt": round(float(b_err_gbt.abs().mean()), 2),
                "live_mae_no_change": round(float(b_err_zero.abs().mean()), 2),
                "live_bias_gbt": round(float(b_err_gbt.mean()), 2),
                "hist_2024_mae_gbt": round(h_gbt, 2),
                "hist_2024_mae_no_change": round(h_zero, 2),
                "hist_2024_bias_gbt": round(h_bias, 2),
            })
        else:
            bucket_rows.append({
                "bucket": b_name,
                "live_n": 0,
                "live_mae_gbt": np.nan,
                "live_mae_no_change": np.nan,
                "live_bias_gbt": np.nan,
                "hist_2024_mae_gbt": round(h_gbt, 2),
                "hist_2024_mae_no_change": round(h_zero, 2),
                "hist_2024_bias_gbt": round(h_bias, 2),
            })
    bucket_comp_df = pd.DataFrame(bucket_rows)

    arrived_df["tracked_hub"] = np.where(
        arrived_df["origin"].isin(hist_hub_df["hub"] if not hist_hub_df.empty else []),
        arrived_df["origin"],
        arrived_df["dest"],
    )
    hub_live = (
        arrived_df.groupby("tracked_hub")
        .apply(
            lambda g: pd.Series({
                "live_n": len(g),
                "live_mae_gbt": float((g["predicted_delta_delay"] - g["actual_delta_delay"]).abs().mean()),
                "live_mae_no_change": float((g["pred_no_change"] - g["actual_delta_delay"]).abs().mean()),
                "live_mean_actual_delta": float(g["actual_delta_delay"].mean()),
            }),
            include_groups=False,
        )
        .reset_index()
        .rename(columns={"tracked_hub": "hub"})
    )
    if not hist_hub_df.empty:
        hub_comp_df = hub_live.merge(
            hist_hub_df[["hub", "mae_gbt", "mae_no_change", "mean_actual"]].rename(
                columns={
                    "mae_gbt": "hist_2024_mae_gbt",
                    "mae_no_change": "hist_2024_mae_no_change",
                    "mean_actual": "hist_2024_mean_actual_delta",
                }
            ),
            on="hub",
            how="inner",
        ).sort_values("live_n", ascending=False, ignore_index=True)
    else:
        hub_comp_df = hub_live

    early_share_pct = 100.0 * float((arrived_df["actual_delta_delay"] < 0).mean())

    return {
        "has_live": True,
        "arrived_count": len(arrived_df),
        "enroute_count": len(enroute_df),
        "total_count": len(scored_df),
        "hist_val_count": hist_val_count,
        "live_gbt_mae": round(live_gbt_mae, 2),
        "live_lane_mae": round(live_lane_mae, 2),
        "live_zero_mae": round(live_zero_mae, 2),
        "hist_gbt_mae": hist_gbt_mae,
        "hist_lane_mae": round(hist_lane_mae, 2),
        "hist_zero_mae": round(hist_zero_mae, 2),
        "live_gain_vs_zero_pct": round(live_gain_vs_zero_pct, 1),
        "hist_gain_vs_zero_pct": round(hist_gain_vs_zero_pct, 1),
        "early_share_pct": round(early_share_pct, 1),
        "comparison_table": comparison_table,
        "bucket_comparison": bucket_comp_df,
        "hub_comparison": hub_comp_df,
        "arrived_df": arrived_df,
        "enroute_df": enroute_df,
    }

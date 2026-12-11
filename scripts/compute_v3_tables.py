#!/usr/bin/env python3
"""Deterministic pure-Python builder for v3 2024 analytics, walkthrough, and Nov 13 outage tables."""

from __future__ import annotations

import glob
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT, PROJECT_ROOT / "dashboard"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from config.hubs import AIRPORT_TZ, HUB_COORDS_NAMED, HUB_REGISTRY, HUBS
from live.spark_gbt_scorer import SparkGBTModel, load_gbt_model
from scripts import compute_final_insights as cfi

MODELS_DIR = PROJECT_ROOT / "models"
RECORDINGS_DIR = PROJECT_ROOT / "data" / "live_recordings"

SPARK_WEEKDAYS: tuple[tuple[int, str], ...] = (
    (2, "Monday"),
    (3, "Tuesday"),
    (4, "Wednesday"),
    (5, "Thursday"),
    (6, "Friday"),
    (7, "Saturday"),
    (1, "Sunday"),
)

TEMPORAL_PERIODS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("Q1 (Jan-Mar)", (1, 2, 3)),
    ("Q2 (Apr-Jun)", (4, 5, 6)),
    ("Q3 (Jul-Sep)", (7, 8, 9)),
    ("Q4 (Oct-Dec)", (10, 11, 12)),
    ("H1 (Jan-Jun)", (1, 2, 3, 4, 5, 6)),
    ("H2 (Jul-Dec)", (7, 8, 9, 10, 11, 12)),
    ("Full 2024", tuple(range(1, 13))),
)

NOV13_PRE_OUTAGE_FILE = "live_session_20261113T151832Z.jsonl"
NOV13_OUTAGE_FILE = "live_session_20261113T231609Z.jsonl"


@dataclass(frozen=True)
class ScoredDataset2024:
    features: pd.DataFrame
    pred_arrival_spark: np.ndarray
    pred_takeoff_spark: np.ndarray
    pred_arrival_mean_fb: np.ndarray
    pred_takeoff_mean_fb: np.ndarray
    missing_lane_mask: np.ndarray
    lane_mean_fallback: float


def _write_csv_atomic(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _clean_json_val(val: Any) -> Any:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, (np.bool_,)):
        return bool(val)
    if pd.isna(val):
        return None
    return val


def load_and_score_2024(model: SparkGBTModel) -> ScoredDataset2024:
    t0 = time.time()
    weather = cfi.load_noaa_2024(cfi.NOAA_DIR)
    weather_indexed = weather.set_index(["icao", "utc_hour"]).sort_index()
    print(f"[NOAA] Loaded {len(weather):,} deduplicated station-hours ({time.time() - t0:.1f}s)")

    lane_df = pd.read_parquet(MODELS_DIR / "lane_mean.parquet")
    lane_mean_fallback = float(lane_df["LaneMeanDelay"].mean())
    lane_lookup = dict(zip(zip(lane_df["Origin"], lane_df["Dest"]), lane_df["LaneMeanDelay"].astype(float)))
    known_lanes = frozenset(lane_lookup.keys())

    bts_paths = cfi.sort_bts_paths(glob.glob(str(cfi.BTS_DIR / "*2024*.csv")))
    if len(bts_paths) != 12:
        raise FileNotFoundError(f"Expected 12 monthly 2024 BTS CSVs in {cfi.BTS_DIR}, found {len(bts_paths)}")

    monthly_frames = []
    missing_lane_count = 0
    for path in bts_paths:
        chunk, missing_lanes = cfi.process_bts_month(path, weather_indexed, lane_lookup, lane_fallback=0.0)
        missing_lane_count += missing_lanes
        monthly_frames.append(chunk)

    features = pd.concat(monthly_frames, ignore_index=True)
    del monthly_frames

    missing_lane_mask = np.fromiter(
        ((o, d) not in known_lanes for o, d in zip(features["Origin"], features["Dest"])),
        dtype=bool,
        count=len(features),
    )
    assert int(missing_lane_mask.sum()) == missing_lane_count

    metrics = json.loads((MODELS_DIR / "training_metrics.json").read_text(encoding="utf-8"))
    expected_n = int(metrics["val_count"])
    assert len(features) == expected_n, f"Flight count mismatch: {len(features):,} vs {expected_n:,}"
    print(f"[BTS] Loaded {len(features):,} flights (diff=+0 vs training_metrics; {time.time() - t0:.1f}s)")

    t_score = time.time()
    pred_arrival_spark = model.predict_df(features)

    takeoff_df = features.loc[:, list(model.feature_names)].copy()
    for key in ("WindSpeed", "Visibility", "Temp", "Ceiling"):
        takeoff_df[f"Dest{key}"] = features[f"Dest{key}_takeoff"]
    pred_takeoff_spark = model.predict_df(takeoff_df)
    del takeoff_df

    # Only unseen training lanes differ between Spark's 0.0 fill and compute_final_insights' mean fill.
    pred_arrival_mean_fb = pred_arrival_spark.copy()
    pred_takeoff_mean_fb = pred_takeoff_spark.copy()
    if missing_lane_mask.any():
        miss_arr = features.loc[missing_lane_mask, list(model.feature_names)].copy()
        miss_arr["LaneMeanDelay"] = np.float32(lane_mean_fallback)
        pred_arrival_mean_fb[missing_lane_mask] = model.predict_df(miss_arr)

        miss_to = miss_arr.copy()
        for key in ("WindSpeed", "Visibility", "Temp", "Ceiling"):
            miss_to[f"Dest{key}"] = features.loc[missing_lane_mask, f"Dest{key}_takeoff"].to_numpy()
        pred_takeoff_mean_fb[missing_lane_mask] = model.predict_df(miss_to)

    print(f"[SCORE] Scored arrival & takeoff GBT passes in {time.time() - t_score:.1f}s")
    return ScoredDataset2024(
        features=features,
        pred_arrival_spark=pred_arrival_spark,
        pred_takeoff_spark=pred_takeoff_spark,
        pred_arrival_mean_fb=pred_arrival_mean_fb,
        pred_takeoff_mean_fb=pred_takeoff_mean_fb,
        missing_lane_mask=missing_lane_mask,
        lane_mean_fallback=lane_mean_fallback,
    )


def _append_volume_accounting(
    summary_df: pd.DataFrame,
    matched: pd.DataFrame,
    group_col: str,
    order: tuple[str, ...],
) -> pd.DataFrame:
    arr_all = matched["ArrDelay"].to_numpy(dtype=np.float64)
    pos_arr_all = np.clip(arr_all, 0.0, None)
    sev_all = matched["delta_delay"].to_numpy(dtype=np.float64) > 15.0

    total_net_arr = float(arr_all.sum())
    total_pos_arr = float(pos_arr_all.sum())
    total_sev = int(sev_all.sum())
    assert total_net_arr > 0.0 and total_pos_arr > 0.0 and total_sev > 0

    group_vals = matched[group_col].to_numpy()
    net_shares: list[float] = []
    pos_shares: list[float] = []
    sev_counts: list[int] = []
    sev_shares: list[float] = []
    raw_net_sum = 0.0
    raw_pos_sum = 0.0
    raw_sev_sum = 0.0

    for label in order:
        mask = group_vals == label
        net_pct = 100.0 * float(arr_all[mask].sum()) / total_net_arr
        pos_pct = 100.0 * float(pos_arr_all[mask].sum()) / total_pos_arr
        n_sev = int(sev_all[mask].sum())
        sev_pct = 100.0 * n_sev / total_sev

        raw_net_sum += net_pct
        raw_pos_sum += pos_pct
        raw_sev_sum += sev_pct

        net_shares.append(round(net_pct, 2))
        pos_shares.append(round(pos_pct, 2))
        sev_counts.append(n_sev)
        sev_shares.append(round(sev_pct, 2))

    assert abs(raw_net_sum - 100.0) < 1e-9, f"net_arr_delay_share_pct unrounded sum={raw_net_sum}"
    assert abs(raw_pos_sum - 100.0) < 1e-9, f"pos_arr_delay_share_pct unrounded sum={raw_pos_sum}"
    assert abs(raw_sev_sum - 100.0) < 1e-9, f"severe_loss_share_pct unrounded sum={raw_sev_sum}"
    assert sum(sev_counts) == total_sev

    out = summary_df.copy()
    out["net_arr_delay_share_pct"] = net_shares
    out["pos_arr_delay_share_pct"] = pos_shares
    out["n_severe_loss_gt_15"] = sev_counts
    out["severe_loss_share_pct"] = sev_shares
    return out


def build_weather_synthesis_tables(ds: ScoredDataset2024) -> tuple[pd.DataFrame, pd.DataFrame]:
    m_mask = ds.features["dest_wx_matched"].to_numpy(dtype=bool)
    matched = ds.features.loc[m_mask].copy()
    assert len(matched) == 3_034_193, f"Expected 3,034,193 matched flights, got {len(matched):,}"

    matched["wind_tier"] = cfi.assign_wind_tier(matched["DestWindSpeed"].to_numpy(dtype=np.float32))
    delta_m = matched["delta_delay"].to_numpy(dtype=np.float64)
    err_nc = np.abs(delta_m)
    err_to = np.abs(ds.pred_takeoff_mean_fb[m_mask] - delta_m)
    err_arr = np.abs(ds.pred_arrival_mean_fb[m_mask] - delta_m)

    regime_base = cfi.summarize_operational_groups(matched, "flight_category", cfi.FLIGHT_CATEGORY_ORDER)
    cats = matched["flight_category"].to_numpy()
    regime_base["mae_no_change"] = [round(float(err_nc[cats == c].mean()), 3) for c in cfi.FLIGHT_CATEGORY_ORDER]
    regime_base["mae_gbt_takeoff_wx"] = [round(float(err_to[cats == c].mean()), 3) for c in cfi.FLIGHT_CATEGORY_ORDER]
    regime_base["mae_gbt_arrival_wx"] = [round(float(err_arr[cats == c].mean()), 3) for c in cfi.FLIGHT_CATEGORY_ORDER]

    prior_regime_path = MODELS_DIR / "weather_regime_insights.csv"
    if prior_regime_path.exists():
        prior_regime = pd.read_csv(prior_regime_path)
        for col in regime_base.columns:
            if col in prior_regime.columns:
                if np.issubdtype(regime_base[col].dtype, np.number):
                    np.testing.assert_allclose(
                        regime_base[col].to_numpy(dtype=float),
                        prior_regime[col].to_numpy(dtype=float),
                        atol=1e-9,
                        err_msg=f"weather_regime_insights mismatch in preserved column {col}",
                    )
                else:
                    assert list(regime_base[col]) == list(prior_regime[col])

    regime_out = _append_volume_accounting(regime_base, matched, "flight_category", cfi.FLIGHT_CATEGORY_ORDER)

    wind_order = tuple(lbl for lbl, _, _ in cfi.WIND_TIER_SPEC)
    wind_base = cfi.summarize_operational_groups(matched, "wind_tier", wind_order)
    prior_wind_path = MODELS_DIR / "wind_tier_insights.csv"
    if prior_wind_path.exists():
        prior_wind = pd.read_csv(prior_wind_path)
        for col in wind_base.columns:
            if col in prior_wind.columns:
                if np.issubdtype(wind_base[col].dtype, np.number):
                    np.testing.assert_allclose(
                        wind_base[col].to_numpy(dtype=float),
                        prior_wind[col].to_numpy(dtype=float),
                        atol=1e-9,
                        err_msg=f"wind_tier_insights mismatch in preserved column {col}",
                    )
                else:
                    assert list(wind_base[col]) == list(prior_wind[col])

    wind_out = _append_volume_accounting(wind_base, matched, "wind_tier", wind_order)
    return regime_out, wind_out


def build_hub_summary_40(ds: ScoredDataset2024) -> pd.DataFrame:
    df = ds.features
    err_hub = pd.read_csv(MODELS_DIR / "error_by_hub.csv").set_index("hub")
    assert len(err_hub) == 40 and set(err_hub.index) == set(HUBS)

    orig_counts = df.groupby("Origin").size()
    dest_counts = df.groupby("Dest").size()
    if int((orig_counts - err_hub["n"]).abs().max()) == 0:
        grouping_axis = "Origin"
    elif int((dest_counts - err_hub["n"]).abs().max()) == 0:
        grouping_axis = "Dest"
    else:
        raise AssertionError("Neither Origin nor Dest matches models/error_by_hub.csv flight counts")

    delta = df["delta_delay"].to_numpy(dtype=np.float64)
    dep = df["DepDelay"].to_numpy(dtype=np.float64)
    arr = df["ArrDelay"].to_numpy(dtype=np.float64)
    lane = df["LaneMeanDelay"].to_numpy(dtype=np.float64)
    pred = ds.pred_arrival_spark

    agg_df = pd.DataFrame(
        {
            "hub": df[grouping_axis].to_numpy(),
            "dep_delay": dep,
            "arr_delay": arr,
            "delta_delay": delta,
            "early_gt_5": (delta < -5.0).astype(np.float64),
            "late_gt_15": (delta > 15.0).astype(np.float64),
            "abs_err_gbt": np.abs(pred - delta),
            "abs_err_lane": np.abs(lane - delta),
            "abs_err_nc": np.abs(delta),
            "bias_gbt": pred - delta,
        }
    )
    grouped = agg_df.groupby("hub", sort=True).agg(
        n_flights=("delta_delay", "size"),
        mean_dep_delay=("dep_delay", "mean"),
        mean_arr_delay=("arr_delay", "mean"),
        mean_delta_delay=("delta_delay", "mean"),
        pct_early_gt_5=("early_gt_5", "mean"),
        pct_late_gt_15=("late_gt_15", "mean"),
        mae_gbt=("abs_err_gbt", "mean"),
        mae_lane_mean=("abs_err_lane", "mean"),
        mae_no_change=("abs_err_nc", "mean"),
        bias_gbt=("bias_gbt", "mean"),
    )

    rows = []
    for hub, r in grouped.iterrows():
        ref = err_hub.loc[hub]
        n = int(r["n_flights"])
        assert n - int(ref["n"]) == 0, f"Hub {hub} count mismatch: {n} vs {int(ref['n'])}"

        mae_gbt = round(float(r["mae_gbt"]), 3)
        mae_lane = round(float(r["mae_lane_mean"]), 3)
        mae_nc = round(float(r["mae_no_change"]), 3)
        bias_gbt = round(float(r["bias_gbt"]), 3)
        mean_delta = round(float(r["mean_delta_delay"]), 3)

        assert abs(mae_gbt - float(ref["mae_gbt"])) <= 1e-6, f"{hub} mae_gbt {mae_gbt} != {ref['mae_gbt']}"
        assert abs(mae_lane - float(ref["mae_lane_mean"])) <= 1e-6, f"{hub} mae_lane {mae_lane} != {ref['mae_lane_mean']}"
        assert abs(mae_nc - float(ref["mae_no_change"])) <= 1e-6, f"{hub} mae_nc {mae_nc} != {ref['mae_no_change']}"
        assert abs(bias_gbt - float(ref["bias_gbt"])) <= 1e-6, f"{hub} bias_gbt {bias_gbt} != {ref['bias_gbt']}"
        assert abs(mean_delta - float(ref["mean_actual"])) <= 1e-6, f"{hub} mean_delta {mean_delta} != {ref['mean_actual']}"

        rows.append(
            {
                "hub": hub,
                "hub_name": HUB_REGISTRY[hub].name,
                "grouping_axis": grouping_axis,
                "n_flights": n,
                "mean_dep_delay": round(float(r["mean_dep_delay"]), 3),
                "mean_arr_delay": round(float(r["mean_arr_delay"]), 3),
                "mean_delta_delay": mean_delta,
                "pct_early_gt_5": round(float(r["pct_early_gt_5"]) * 100.0, 2),
                "pct_late_gt_15": round(float(r["pct_late_gt_15"]) * 100.0, 2),
                "mae_gbt": mae_gbt,
                "mae_lane_mean": mae_lane,
                "mae_no_change": mae_nc,
                "bias_gbt": bias_gbt,
            }
        )

    out = pd.DataFrame(rows).sort_values(["mae_gbt", "hub"], ascending=[False, True]).reset_index(drop=True)
    assert len(out) == 40
    assert int(out["n_flights"].sum()) == 3_041_312
    assert (out["mae_gbt"] < out["mae_lane_mean"]).all()
    assert (out["mae_gbt"] < out["mae_no_change"]).all()
    return out


def build_weekday_insights_2024(ds: ScoredDataset2024) -> pd.DataFrame:
    df = ds.features
    total = len(df)
    dow = df["DayOfWeek"].to_numpy(dtype=np.int32)
    dep = df["DepDelay"].to_numpy(dtype=np.float64)
    arr = df["ArrDelay"].to_numpy(dtype=np.float64)
    delta = df["delta_delay"].to_numpy(dtype=np.float64)
    lane = df["LaneMeanDelay"].to_numpy(dtype=np.float64)

    err_nc = np.abs(delta)
    err_lane = np.abs(lane - delta)
    err_to = np.abs(ds.pred_takeoff_spark - delta)
    err_arr = np.abs(ds.pred_arrival_spark - delta)

    rows = []
    raw_share_sum = 0.0
    for spark_dow, name in SPARK_WEEKDAYS:
        mask = dow == spark_dow
        n = int(mask.sum())
        share = 100.0 * n / total
        raw_share_sum += share
        rows.append(
            {
                "day_of_week": spark_dow,
                "weekday_name": name,
                "n_flights": n,
                "share_pct": round(share, 2),
                "mean_dep_delay": round(float(dep[mask].mean()), 3),
                "mean_arr_delay": round(float(arr[mask].mean()), 3),
                "mean_delta_delay": round(float(delta[mask].mean()), 3),
                "pct_late_gt_15": round(float((delta[mask] > 15.0).mean() * 100.0), 2),
                "mae_no_change": round(float(err_nc[mask].mean()), 4),
                "mae_lane_mean": round(float(err_lane[mask].mean()), 4),
                "mae_gbt_takeoff_wx": round(float(err_to[mask].mean()), 4),
                "mae_gbt_arrival_wx": round(float(err_arr[mask].mean()), 4),
            }
        )

    out = pd.DataFrame(rows)
    assert len(out) == 7
    assert int(out["n_flights"].sum()) == 3_041_312
    assert abs(raw_share_sum - 100.0) < 1e-9
    return out


def build_temporal_stability_2024(ds: ScoredDataset2024) -> pd.DataFrame:
    df = ds.features
    months = df["Month"].to_numpy(dtype=np.int32)
    arr = df["ArrDelay"].to_numpy(dtype=np.float64)
    delta = df["delta_delay"].to_numpy(dtype=np.float64)
    lane = df["LaneMeanDelay"].to_numpy(dtype=np.float64)

    err_nc = np.abs(delta)
    err_lane = np.abs(lane - delta)
    err_to = np.abs(ds.pred_takeoff_spark - delta)
    err_arr = np.abs(ds.pred_arrival_spark - delta)

    rows = []
    for period, month_tuple in TEMPORAL_PERIODS:
        mask = np.isin(months, month_tuple)
        n = int(mask.sum())
        m_nc = float(err_nc[mask].mean())
        m_lane = float(err_lane[mask].mean())
        m_to = float(err_to[mask].mean())
        m_arr = float(err_arr[mask].mean())
        rows.append(
            {
                "period": period,
                "n_flights": n,
                "mean_arr_delay": round(float(arr[mask].mean()), 3),
                "mean_delta_delay": round(float(delta[mask].mean()), 3),
                "pct_late_gt_15": round(float((delta[mask] > 15.0).mean() * 100.0), 2),
                "mae_no_change": round(m_nc, 4),
                "mae_lane_mean": round(m_lane, 4),
                "mae_gbt_takeoff_wx": round(m_to, 4),
                "mae_gbt_arrival_wx": round(m_arr, 4),
                "gain_arrival_pct": round(100.0 * (m_nc - m_arr) / m_nc, 2),
                "gain_takeoff_pct": round(100.0 * (m_nc - m_to) / m_nc, 2),
            }
        )

    out = pd.DataFrame(rows)
    by_p = out.set_index("period")["n_flights"]
    assert int(by_p["Q1 (Jan-Mar)"] + by_p["Q2 (Apr-Jun)"]) == int(by_p["H1 (Jan-Jun)"])
    assert int(by_p["Q3 (Jul-Sep)"] + by_p["Q4 (Oct-Dec)"]) == int(by_p["H2 (Jul-Dec)"])
    assert int(by_p["H1 (Jan-Jun)"] + by_p["H2 (Jul-Dec)"]) == int(by_p["Full 2024"]) == 3_041_312

    metrics = json.loads((MODELS_DIR / "training_metrics.json").read_text(encoding="utf-8"))
    full_row = out.loc[out["period"] == "Full 2024"].iloc[0]
    assert abs(float(full_row["mae_gbt_arrival_wx"]) - float(metrics["gbt_mae"])) < 1e-4
    assert abs(float(full_row["mae_lane_mean"]) - float(metrics["b2_mae"])) < 1e-4
    assert abs(float(full_row["mae_no_change"]) - float(metrics["b1_mae"])) < 1e-4
    return out


def _load_raw_noaa_station(icao: str) -> tuple[pd.DataFrame, str]:
    matches = sorted(glob.glob(str(cfi.NOAA_DIR / f"{icao}_*.csv")))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected 1 NOAA 2024 CSV for {icao}, found {matches}")
    fpath = Path(matches[0])
    raw = pd.read_csv(fpath, usecols=["DATE", "WND", "VIS", "TMP", "CIG"], dtype=str)
    obs = pd.to_datetime(raw["DATE"], errors="coerce", utc=True)
    raw = raw.loc[obs.notna()].copy()
    raw["utc_hour"] = obs.loc[obs.notna()].dt.floor("h")

    wnd_raw = pd.to_numeric(raw["WND"].str.split(",").str[3], errors="coerce")
    vis_raw = pd.to_numeric(raw["VIS"].str.split(",").str[0], errors="coerce")
    tmp_raw = pd.to_numeric(raw["TMP"].str.extract(r"^([+-]?\d+)")[0], errors="coerce")
    cig_raw = pd.to_numeric(raw["CIG"].str.split(",").str[0], errors="coerce")

    raw["wind_speed_mps"] = np.where(wnd_raw >= 9999, np.nan, wnd_raw / 10.0)
    raw["visibility_m"] = np.where(vis_raw >= 999999, np.nan, vis_raw)
    raw["temp_c"] = np.where(np.abs(tmp_raw) >= 9999, np.nan, tmp_raw / 10.0)
    raw["cig_raw_code"] = cig_raw
    raw["ceiling_m"] = np.where(cig_raw.isna() | (cig_raw >= 99999), 22000.0, cig_raw)

    indexed = raw.drop_duplicates(subset=["utc_hour"], keep="first").set_index("utc_hour")
    rel_file = str(fpath.relative_to(PROJECT_ROOT))
    return indexed, rel_file


def build_real_flight_walkthrough_2024(model: SparkGBTModel) -> dict[str, Any]:
    kjfk, kjfk_file = _load_raw_noaa_station("KJFK")
    ksfo, ksfo_file = _load_raw_noaa_station("KSFO")

    lane_df = pd.read_parquet(MODELS_DIR / "lane_mean.parquet")
    lane_jfk_sfo = float(
        lane_df.loc[(lane_df["Origin"] == "JFK") & (lane_df["Dest"] == "SFO"), "LaneMeanDelay"].iloc[0]
    )

    usecols = [
        "FlightDate",
        "Reporting_Airline",
        "Flight_Number_Reporting_Airline",
        "Origin",
        "Dest",
        "CRSDepTime",
        "WheelsOff",
        "CRSArrTime",
        "DepDelay",
        "ArrDelay",
        "Cancelled",
        "Diverted",
        "Distance",
    ]

    dow_name = dict(SPARK_WEEKDAYS)
    candidates: list[tuple[tuple[int, float, str, int], dict[str, Any]]] = []

    for month in (1, 2, 12):
        matches = sorted(glob.glob(str(cfi.BTS_DIR / f"*2024_{month}.csv")))
        if not matches:
            continue
        bts_path = Path(matches[0])
        df = pd.read_csv(bts_path, usecols=usecols, low_memory=False)
        for col in (
            "CRSDepTime",
            "DepDelay",
            "WheelsOff",
            "CRSArrTime",
            "ArrDelay",
            "Cancelled",
            "Diverted",
            "Distance",
        ):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        sub = df.loc[
            (df["Origin"] == "JFK")
            & (df["Dest"] == "SFO")
            & (df["Cancelled"] == 0)
            & (df["Diverted"] == 0)
            & df["DepDelay"].between(10.0, 45.0)
            & df["ArrDelay"].notna()
            & df["WheelsOff"].between(1600.0, 1859.0)
            & df["CRSArrTime"].between(1900.0, 2230.0)
            & df["CRSDepTime"].notna()
            & df["Distance"].notna()
        ].copy()
        if sub.empty:
            continue

        sub["delta_delay"] = sub["ArrDelay"] - sub["DepDelay"]
        sub = sub.loc[sub["delta_delay"].between(-20.0, -5.0)].copy()
        if sub.empty:
            continue

        flight_dates = pd.to_datetime(sub["FlightDate"], format="%Y-%m-%d")
        sub["DayOfWeek"] = cfi.spark_dayofweek(flight_dates)
        crs_dep_local = cfi.hhmm_to_local_ts(sub["FlightDate"], sub["CRSDepTime"])
        wo_local = cfi.hhmm_to_local_ts(sub["FlightDate"], sub["WheelsOff"])
        arr_local = cfi.hhmm_to_local_ts(sub["FlightDate"], sub["CRSArrTime"])

        crs_dep_utc = cfi.localize_to_utc(crs_dep_local, sub["Origin"])
        wo_utc_raw = cfi.localize_to_utc(wo_local, sub["Origin"])
        arr_utc_raw = cfi.localize_to_utc(arr_local, sub["Dest"])

        one_day = pd.Timedelta(days=1)
        one_hour = pd.Timedelta(hours=1)
        wo_utc = wo_utc_raw.where(~(wo_utc_raw < (crs_dep_utc - one_hour)), wo_utc_raw + one_day)
        arr_utc = arr_utc_raw.where(~(arr_utc_raw < crs_dep_utc), arr_utc_raw + one_day)

        sub["crs_dep_local"] = crs_dep_local
        sub["wo_local"] = wo_local
        sub["arr_local"] = arr_local
        sub["crs_dep_utc"] = crs_dep_utc
        sub["wo_utc"] = wo_utc
        sub["arr_utc"] = arr_utc
        sub["wo_hour"] = wo_utc.dt.floor("h")
        sub["arr_hour"] = arr_utc.dt.floor("h")

        rollover_mask = (
            (sub["wo_utc"].dt.strftime("%Y-%m-%d") == sub["FlightDate"])
            & (sub["arr_utc"].dt.strftime("%Y-%m-%d") == (flight_dates + one_day).dt.strftime("%Y-%m-%d"))
        )
        sub = sub.loc[rollover_mask]

        for _, row in sub.iterrows():
            wh, ah = row["wo_hour"], row["arr_hour"]
            if wh not in kjfk.index or ah not in ksfo.index or wh not in ksfo.index:
                continue
            ow, dw, tw = kjfk.loc[wh], ksfo.loc[ah], ksfo.loc[wh]

            # Require non-missing wind, visibility, temperature, and non-99999 explicit ceiling across all 3 readings.
            if any(
                pd.isna(v)
                for v in (
                    ow["wind_speed_mps"],
                    ow["visibility_m"],
                    ow["temp_c"],
                    ow["cig_raw_code"],
                    dw["wind_speed_mps"],
                    dw["visibility_m"],
                    dw["temp_c"],
                    dw["cig_raw_code"],
                    tw["wind_speed_mps"],
                    tw["visibility_m"],
                    tw["temp_c"],
                    tw["cig_raw_code"],
                )
            ):
                continue
            if any(float(x["cig_raw_code"]) >= 99999.0 for x in (ow, dw, tw)):
                continue

            feats_arr = {
                "DepDelay": float(row["DepDelay"]),
                "Distance": float(row["Distance"]),
                "DepHourUTC": float(row["wo_utc"].hour),
                "ArrHourUTC": float(row["arr_utc"].hour),
                "DayOfWeek": int(row["DayOfWeek"]),
                "LaneMeanDelay": round(lane_jfk_sfo, 6),
                "DestWindSpeed": float(dw["wind_speed_mps"]),
                "DestVisibility": float(dw["visibility_m"]),
                "DestTemp": float(dw["temp_c"]),
                "DestCeiling": float(dw["ceiling_m"]),
                "OriginWindSpeed": float(ow["wind_speed_mps"]),
                "OriginVisibility": float(ow["visibility_m"]),
                "OriginCeiling": float(ow["ceiling_m"]),
                "OriginTemp": float(ow["temp_c"]),
            }
            feats_to = dict(feats_arr)
            feats_to.update(
                {
                    "DestWindSpeed": float(tw["wind_speed_mps"]),
                    "DestVisibility": float(tw["visibility_m"]),
                    "DestTemp": float(tw["temp_c"]),
                    "DestCeiling": float(tw["ceiling_m"]),
                }
            )

            df_arr = pd.DataFrame([{**feats_arr, "LaneMeanDelay": lane_jfk_sfo}])
            df_to = pd.DataFrame([{**feats_to, "LaneMeanDelay": lane_jfk_sfo}])
            pred_arr = float(model.predict_df(df_arr)[0])
            pred_to = float(model.predict_df(df_to)[0])

            actual_delta = float(row["delta_delay"])
            dep_delay = float(row["DepDelay"])
            arr_delay = float(row["ArrDelay"])
            err_nc = abs(actual_delta)
            err_lane = abs(lane_jfk_sfo - actual_delta)
            err_arr = abs(pred_arr - actual_delta)
            err_to = abs(pred_to - actual_delta)

            if not (err_arr < err_nc and err_to < err_nc):
                continue

            # Prefer non-trivial weather (non-zero winds everywhere and finite <22000 m destination ceiling).
            has_rich_wx = (
                float(ow["wind_speed_mps"]) > 0.0
                and float(dw["wind_speed_mps"]) > 0.0
                and float(tw["wind_speed_mps"]) > 0.0
                and float(dw["ceiling_m"]) < 22000.0
            )
            rank_key = (0 if has_rich_wx else 1, round(err_arr, 6), str(row["FlightDate"]), int(row["Flight_Number_Reporting_Airline"]))

            orig_cat = str(
                cfi.classify_flight_category(
                    np.array([float(ow["visibility_m"])]),
                    np.array([float(ow["ceiling_m"])]),
                )[0]
            )
            dest_arr_cat = str(
                cfi.classify_flight_category(
                    np.array([float(dw["visibility_m"])]),
                    np.array([float(dw["ceiling_m"])]),
                )[0]
            )
            dest_to_cat = str(
                cfi.classify_flight_category(
                    np.array([float(tw["visibility_m"])]),
                    np.array([float(tw["ceiling_m"])]),
                )[0]
            )

            record = {
                "selection_note": (
                    "Real completed winter 2024 JFK->SFO flight (standard time EST UTC-5 / PST UTC-8) "
                    "demonstrating timezone conversion, UTC midnight rollover, non-trivial real NOAA ISD "
                    "parsing with zero WX_FILL fallbacks, and strong SparkGBTModel recovery improvement "
                    "over the No-Change baseline."
                ),
                "bts_raw": {
                    "source_file": str(bts_path.relative_to(PROJECT_ROOT)),
                    "FlightDate": str(row["FlightDate"]),
                    "Reporting_Airline": str(row["Reporting_Airline"]),
                    "Flight_Number_Reporting_Airline": int(row["Flight_Number_Reporting_Airline"]),
                    "Origin": "JFK",
                    "Dest": "SFO",
                    "CRSDepTime": int(row["CRSDepTime"]),
                    "WheelsOff": int(row["WheelsOff"]),
                    "CRSArrTime": int(row["CRSArrTime"]),
                    "DepDelay": dep_delay,
                    "ArrDelay": arr_delay,
                    "delta_delay": actual_delta,
                    "Distance": float(row["Distance"]),
                },
                "timestamps": {
                    "origin_tz": AIRPORT_TZ["JFK"],
                    "dest_tz": AIRPORT_TZ["SFO"],
                    "origin_utc_offset": "UTC-05:00",
                    "dest_utc_offset": "UTC-08:00",
                    "day_of_week_spark": int(row["DayOfWeek"]),
                    "weekday_name": dow_name[int(row["DayOfWeek"])],
                    "crs_dep_local": row["crs_dep_local"].strftime("%Y-%m-%d %H:%M EST"),
                    "crs_dep_utc": row["crs_dep_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "wheels_off_local": row["wo_local"].strftime("%Y-%m-%d %H:%M EST"),
                    "wheels_off_utc": row["wo_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "wheels_off_hour_utc": wh.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "crs_arr_local": row["arr_local"].strftime("%Y-%m-%d %H:%M PST"),
                    "crs_arr_utc": row["arr_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "sched_arr_hour_utc": ah.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "utc_midnight_rollover": True,
                    "DepHourUTC": float(row["wo_utc"].hour),
                    "ArrHourUTC": float(row["arr_utc"].hour),
                },
                "noaa_weather": {
                    "origin_at_wheels_off": {
                        "icao": "KJFK",
                        "source_file": kjfk_file,
                        "utc_hour": wh.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "raw": {
                            "DATE": str(ow["DATE"]),
                            "WND": str(ow["WND"]),
                            "VIS": str(ow["VIS"]),
                            "TMP": str(ow["TMP"]),
                            "CIG": str(ow["CIG"]),
                        },
                        "parsed": {
                            "OriginWindSpeed": float(ow["wind_speed_mps"]),
                            "OriginVisibility": float(ow["visibility_m"]),
                            "OriginTemp": float(ow["temp_c"]),
                            "OriginCeiling": float(ow["ceiling_m"]),
                            "flight_category": orig_cat,
                        },
                        "used_wx_fill": False,
                    },
                    "dest_at_sched_arrival": {
                        "icao": "KSFO",
                        "source_file": ksfo_file,
                        "utc_hour": ah.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "raw": {
                            "DATE": str(dw["DATE"]),
                            "WND": str(dw["WND"]),
                            "VIS": str(dw["VIS"]),
                            "TMP": str(dw["TMP"]),
                            "CIG": str(dw["CIG"]),
                        },
                        "parsed": {
                            "DestWindSpeed": float(dw["wind_speed_mps"]),
                            "DestVisibility": float(dw["visibility_m"]),
                            "DestTemp": float(dw["temp_c"]),
                            "DestCeiling": float(dw["ceiling_m"]),
                            "flight_category": dest_arr_cat,
                        },
                        "used_wx_fill": False,
                    },
                    "dest_at_takeoff": {
                        "icao": "KSFO",
                        "source_file": ksfo_file,
                        "utc_hour": wh.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "raw": {
                            "DATE": str(tw["DATE"]),
                            "WND": str(tw["WND"]),
                            "VIS": str(tw["VIS"]),
                            "TMP": str(tw["TMP"]),
                            "CIG": str(tw["CIG"]),
                        },
                        "parsed": {
                            "DestWindSpeed_takeoff": float(tw["wind_speed_mps"]),
                            "DestVisibility_takeoff": float(tw["visibility_m"]),
                            "DestTemp_takeoff": float(tw["temp_c"]),
                            "DestCeiling_takeoff": float(tw["ceiling_m"]),
                            "flight_category": dest_to_cat,
                        },
                        "used_wx_fill": False,
                    },
                },
                "features_arrival_wx": feats_arr,
                "features_takeoff_wx": feats_to,
                "predictions": {
                    "LaneMeanDelay": round(lane_jfk_sfo, 4),
                    "pred_delta_no_change": 0.0,
                    "pred_delta_lane_mean": round(lane_jfk_sfo, 4),
                    "pred_delta_arrival_wx": round(pred_arr, 4),
                    "pred_delta_takeoff_wx": round(pred_to, 4),
                    "pred_arr_delay_no_change": round(dep_delay, 2),
                    "pred_arr_delay_lane_mean": round(dep_delay + lane_jfk_sfo, 2),
                    "pred_arr_delay_arrival_wx": round(dep_delay + pred_arr, 2),
                    "pred_arr_delay_takeoff_wx": round(dep_delay + pred_to, 2),
                    "actual_delta_delay": actual_delta,
                    "actual_arr_delay": arr_delay,
                    "abs_err_no_change": round(err_nc, 3),
                    "abs_err_lane_mean": round(err_lane, 3),
                    "abs_err_arrival_wx": round(err_arr, 3),
                    "abs_err_takeoff_wx": round(err_to, 3),
                },
            }
            candidates.append((rank_key, record))

    if not candidates:
        raise RuntimeError("No real 2024 winter JFK->SFO flight met all walkthrough criteria")

    candidates.sort(key=lambda item: item[0])
    chosen = candidates[0][1]
    assert chosen["timestamps"]["utc_midnight_rollover"] is True
    assert chosen["noaa_weather"]["origin_at_wheels_off"]["used_wx_fill"] is False
    assert chosen["noaa_weather"]["dest_at_sched_arrival"]["used_wx_fill"] is False
    assert chosen["noaa_weather"]["dest_at_takeoff"]["used_wx_fill"] is False
    return chosen


def _load_jsonl_buckets(path: Path) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            buckets.setdefault(rec["topic"], []).append(rec["value"])
    return buckets


def _summarize_nov13_session(path: Path, lr: Any) -> dict[str, Any]:
    buckets = _load_jsonl_buckets(path)
    flights_df = pd.DataFrame(buckets.get("live_flights", []))
    weather_raw = pd.DataFrame(buckets.get("weather", []))
    faa_raw = pd.DataFrame(buckets.get("airport_status", []))

    weather_df = lr._enrich_weather(weather_raw)
    faa_df = lr._enrich_faa(faa_raw)

    all_ts: list[str] = []
    for df in (flights_df, weather_df, faa_df):
        if not df.empty and "fetched_at" in df.columns:
            all_ts.extend(df["fetched_at"].dropna().astype(str).tolist())
    utc_start = min(all_ts)
    utc_end = max(all_ts)
    dur_min = round((pd.Timestamp(utc_end) - pd.Timestamp(utc_start)).total_seconds() / 60.0, 2)

    snapshots: list[dict[str, Any]] = []
    if not flights_df.empty:
        for ts, grp in flights_df.groupby("fetched_at", sort=True):
            traffic = lr._traffic_from_flights(grp, HUB_COORDS_NAMED)
            nearby_sum = int(traffic["aircraft_nearby"].sum()) if not traffic.empty else 0
            airborne = grp[(grp["on_ground"] == False) & grp["lat"].notna() & grp["lon"].notna()]  # noqa: E712
            snapshots.append(
                {
                    "fetched_at": str(ts),
                    "us_airborne_aircraft": int(len(airborne)),
                    "aircraft_within_100km_of_40_hubs": nearby_sum,
                }
            )

    opening = snapshots[0]
    closing = snapshots[-1]
    peak = max(snapshots, key=lambda s: (s["aircraft_within_100km_of_40_hubs"], s["fetched_at"]))
    trough = min(snapshots, key=lambda s: (s["aircraft_within_100km_of_40_hubs"], s["fetched_at"]))

    hub_set = frozenset(HUBS)
    faa_active = faa_df[faa_df["airport"].isin(hub_set) & (faa_df["delay_severity"] > 0)].copy()

    def _wx_at(ap: str, ref_ts: str) -> tuple[str | None, int]:
        w_ap = weather_df[weather_df["airport"] == ap].sort_values("fetched_at")
        if w_ap.empty:
            return None, 0
        prior = w_ap[w_ap["fetched_at"] <= ref_ts]
        pick = prior.iloc[-1] if not prior.empty else w_ap.iloc[0]
        return str(pick["flight_category"]), int(pick["weather_severity"])

    def _stress_score(wx_sev: int, faa_sev: int) -> tuple[int, str]:
        raw = min(6, max(0, wx_sev + faa_sev))
        stress = max(raw, 2) if faa_sev > 0 else raw
        return stress, str(lr.STRESS_LABEL[stress])

    hub_events: list[dict[str, Any]] = []
    if not faa_active.empty:
        for hub, grp in faa_active.groupby("airport", sort=True):
            grp_sorted = grp.sort_values("fetched_at")
            first_ts = str(grp_sorted["fetched_at"].iloc[0])
            last_ts = str(grp_sorted["fetched_at"].iloc[-1])

            peak_row = grp.sort_values(
                ["delay_severity", "avg_delay_min", "fetched_at"],
                ascending=[False, False, False],
                na_position="last",
            ).iloc[0]
            peak_ts = str(peak_row["fetched_at"])
            max_faa_sev = int(peak_row["delay_severity"])
            max_avg_min = _clean_json_val(peak_row["avg_delay_min"])

            wx_open_cat, wx_open_sev = _wx_at(hub, first_ts)
            first_faa_sev = int(grp_sorted[grp_sorted["fetched_at"] == first_ts]["delay_severity"].max())
            stress_open, label_open = _stress_score(wx_open_sev, first_faa_sev)

            wx_peak_cat, wx_peak_sev = _wx_at(hub, peak_ts)
            stress_peak, label_peak = _stress_score(wx_peak_sev, max_faa_sev)

            max_stress_seen = stress_open
            for ts_i, ts_grp in grp_sorted.groupby("fetched_at"):
                _, w_s = _wx_at(hub, str(ts_i))
                s_i, _ = _stress_score(w_s, int(ts_grp["delay_severity"].max()))
                if s_i > max_stress_seen:
                    max_stress_seen = s_i

            prog_cols = ["delay_type", "reason", "avg", "min", "max", "avg_delay_min", "delay_severity"]
            avail_cols = [c for c in prog_cols if c in grp.columns]
            programs = [
                {k: _clean_json_val(v) for k, v in rec.items()}
                for rec in grp[avail_cols].drop_duplicates().to_dict("records")
            ]

            hub_events.append(
                {
                    "hub": hub,
                    "hub_name": HUB_REGISTRY[hub].name,
                    "first_seen_utc": first_ts,
                    "last_seen_utc": last_ts,
                    "poll_count": int(grp["fetched_at"].nunique()),
                    "row_count": int(len(grp)),
                    "delay_types": sorted(grp["delay_type"].dropna().astype(str).unique().tolist()),
                    "reasons": sorted(grp["reason"].dropna().astype(str).unique().tolist()),
                    "peak_faa_utc": peak_ts,
                    "peak_delay_type": _clean_json_val(peak_row.get("delay_type")),
                    "peak_reason": _clean_json_val(peak_row.get("reason")),
                    "peak_raw_avg": _clean_json_val(peak_row.get("avg")),
                    "peak_raw_min": _clean_json_val(peak_row.get("min")),
                    "peak_raw_max": _clean_json_val(peak_row.get("max")),
                    "max_avg_delay_min": round(float(max_avg_min), 1) if max_avg_min is not None else None,
                    "max_faa_severity": max_faa_sev,
                    "weather_category_at_opening": wx_open_cat,
                    "weather_severity_at_opening": wx_open_sev,
                    "hub_stress_at_opening": stress_open,
                    "stress_label_at_opening": label_open,
                    "weather_category_at_peak_faa": wx_peak_cat,
                    "weather_severity_at_peak_faa": wx_peak_sev,
                    "hub_stress_at_peak_faa": stress_peak,
                    "stress_label_at_peak_faa": label_peak,
                    "max_hub_stress_in_session": max_stress_seen,
                    "max_stress_label_in_session": str(lr.STRESS_LABEL[max_stress_seen]),
                    "programs_observed": programs,
                }
            )

    hub_events.sort(
        key=lambda e: (
            -(e["max_avg_delay_min"] if e["max_avg_delay_min"] is not None else -1.0),
            -e["max_faa_severity"],
            e["hub"],
        )
    )

    fl_latest = lr._latest_snapshot(flights_df)
    tr_latest = lr._traffic_from_flights(fl_latest, HUB_COORDS_NAMED)
    feeds = lr.prepare_live_feeds(weather_raw, faa_raw, tr_latest, "Recorded live session")
    final_hubs = lr.build_hub_state(feeds, HUB_COORDS_NAMED)
    stressed_final = final_hubs[(final_hubs["faa_severity"] > 0) | (final_hubs["stress"] >= 2)]
    final_hub_state = [
        {
            "hub": str(r["airport"]),
            "hub_name": str(r["name"]),
            "stress": int(r["stress"]),
            "stress_label": str(r["stress_label"]),
            "flight_category": _clean_json_val(r.get("flight_category")),
            "weather_severity": int(r["weather_severity"]),
            "faa_severity": int(r["faa_severity"]),
            "faa_avg_delay_min": _clean_json_val(r.get("faa_avg_delay_min")),
            "faa_programs": _clean_json_val(r.get("faa_programs")),
            "aircraft_nearby": int(r["aircraft_nearby"]),
        }
        for _, r in stressed_final.iterrows()
    ]

    return {
        "source_file": str(path.relative_to(PROJECT_ROOT)),
        "utc_start": utc_start,
        "utc_end": utc_end,
        "duration_minutes": dur_min,
        "record_counts_by_topic": {k: len(v) for k, v in sorted(buckets.items())},
        "opensky_snapshot_count": len(snapshots),
        "opening_snapshot": opening,
        "peak_nearby_snapshot": peak,
        "trough_nearby_snapshot": trough,
        "closing_snapshot": closing,
        "snapshots": snapshots,
        "faa_hub_events": hub_events,
        "final_snapshot_stressed_hubs": final_hub_state,
    }


def build_nov13_outage_summary() -> dict[str, Any]:
    for name in ("streamlit", "streamlit.runtime", "streamlit.runtime.caching", "streamlit.runtime.scriptrunner_utils"):
        logging.getLogger(name).setLevel(logging.ERROR)
    import live_radar as lr

    pre_path = RECORDINGS_DIR / NOV13_PRE_OUTAGE_FILE
    outage_path = RECORDINGS_DIR / NOV13_OUTAGE_FILE
    for p in (pre_path, outage_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing Nov 13 live recording: {p}")

    pre = _summarize_nov13_session(pre_path, lr)
    outage = _summarize_nov13_session(outage_path, lr)

    open_pre = pre["opening_snapshot"]
    open_out = outage["opening_snapshot"]
    peak_pre = pre["peak_nearby_snapshot"]
    trough_out = outage["trough_nearby_snapshot"]

    assert open_pre["aircraft_within_100km_of_40_hubs"] == 2611
    assert open_out["aircraft_within_100km_of_40_hubs"] == 533

    def _drop_stats(before: int, after: int) -> dict[str, Any]:
        abs_drop = before - after
        pct = round(100.0 * abs_drop / before, 2)
        return {"before": before, "after": after, "abs_drop": abs_drop, "drop_pct": pct}

    outage_events = outage.pop("faa_hub_events")
    pre_events = pre.pop("faa_hub_events")

    return {
        "event_date": "2026-11-13",
        "haversine_radius_km": float(lr.RADIUS_KM),
        "hub_count": len(HUBS),
        "source_files": [pre["source_file"], outage["source_file"]],
        "airspace_drop_comparisons": {
            "opening_to_opening_nearby_100km": {
                **_drop_stats(
                    open_pre["aircraft_within_100km_of_40_hubs"],
                    open_out["aircraft_within_100km_of_40_hubs"],
                ),
                "before_utc": open_pre["fetched_at"],
                "after_utc": open_out["fetched_at"],
            },
            "opening_to_opening_us_airborne": {
                **_drop_stats(open_pre["us_airborne_aircraft"], open_out["us_airborne_aircraft"]),
                "before_utc": open_pre["fetched_at"],
                "after_utc": open_out["fetched_at"],
            },
            "peak_to_trough_nearby_100km": {
                **_drop_stats(
                    peak_pre["aircraft_within_100km_of_40_hubs"],
                    trough_out["aircraft_within_100km_of_40_hubs"],
                ),
                "before_utc": peak_pre["fetched_at"],
                "after_utc": trough_out["fetched_at"],
            },
            "opening_to_trough_nearby_100km": {
                **_drop_stats(
                    open_pre["aircraft_within_100km_of_40_hubs"],
                    trough_out["aircraft_within_100km_of_40_hubs"],
                ),
                "before_utc": open_pre["fetched_at"],
                "after_utc": trough_out["fetched_at"],
            },
        },
        "outage_session_faa_hub_events": outage_events,
        "pre_outage_session_faa_hub_events": pre_events,
        "sessions": {
            "pre_outage": pre,
            "outage": outage,
        },
    }


def main() -> None:
    t0 = time.time()
    model = load_gbt_model()
    ds = load_and_score_2024(model)

    regime_df, wind_df = build_weather_synthesis_tables(ds)
    hub_df = build_hub_summary_40(ds)
    weekday_df = build_weekday_insights_2024(ds)
    temporal_df = build_temporal_stability_2024(ds)
    walkthrough = build_real_flight_walkthrough_2024(model)
    nov13 = build_nov13_outage_summary()

    _write_csv_atomic(MODELS_DIR / "weather_regime_insights.csv", regime_df)
    _write_csv_atomic(MODELS_DIR / "wind_tier_insights.csv", wind_df)
    _write_csv_atomic(MODELS_DIR / "hub_summary_40.csv", hub_df)
    _write_csv_atomic(MODELS_DIR / "weekday_insights_2024.csv", weekday_df)
    _write_csv_atomic(MODELS_DIR / "temporal_stability_2024.csv", temporal_df)
    _write_json_atomic(MODELS_DIR / "real_flight_walkthrough_2024.json", walkthrough)
    _write_json_atomic(MODELS_DIR / "nov13_outage_summary.json", nov13)

    print("\n=== 1a. models/weather_regime_insights.csv ===")
    print(regime_df.to_string(index=False))
    print("\n=== 1b. models/wind_tier_insights.csv ===")
    print(wind_df.to_string(index=False))
    print("\n=== 2. models/hub_summary_40.csv (top 5 & bottom 5) ===")
    print(pd.concat([hub_df.head(5), hub_df.tail(5)]).to_string(index=False))
    print("\n=== 3. models/weekday_insights_2024.csv ===")
    print(weekday_df.to_string(index=False))
    print("\n=== 4. models/temporal_stability_2024.csv ===")
    print(temporal_df.to_string(index=False))
    print("\n=== 5. models/real_flight_walkthrough_2024.json ===")
    print(json.dumps(walkthrough, indent=2))
    print("\n=== 6. models/nov13_outage_summary.json (headline) ===")
    print(
        json.dumps(
            {
                "airspace_drop_comparisons": nov13["airspace_drop_comparisons"],
                "outage_hub_events": [
                    {
                        k: e[k]
                        for k in (
                            "hub",
                            "peak_delay_type",
                            "peak_reason",
                            "max_avg_delay_min",
                            "max_faa_severity",
                            "weather_category_at_opening",
                            "hub_stress_at_opening",
                            "weather_category_at_peak_faa",
                            "hub_stress_at_peak_faa",
                            "max_hub_stress_in_session",
                        )
                    }
                    for e in nov13["outage_session_faa_hub_events"]
                ],
            },
            indent=2,
        )
    )
    print(f"\n[DONE] All v3 tables verified and written in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Deterministic pure-Python 2024 BTS + NOAA feature builder and operational insight tables."""

import glob
import json
import os
import re
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.hubs import AIRPORT_TZ, HUB_REGISTRY

BTS_DIR = PROJECT_ROOT / "data" / "raw" / "bts"
NOAA_DIR = PROJECT_ROOT / "data" / "raw" / "noaa" / "2024"
MODELS_DIR = PROJECT_ROOT / "models"
PARQUET_OUT = Path("/tmp/bts_noaa_2024_features.parquet")

BTS_USECOLS = [
    "FlightDate",
    "Origin",
    "Dest",
    "CRSDepTime",
    "DepDelay",
    "WheelsOff",
    "CRSArrTime",
    "ArrDelay",
    "Cancelled",
    "Diverted",
    "Distance",
]

WX_FILL = {
    "WindSpeed": 3.5,
    "Visibility": 9000.0,
    "Ceiling": 22000.0,
    "Temp": 15.0,
}

WX_SOURCE_MAP = {
    "wind_speed_mps": "WindSpeed",
    "visibility_m": "Visibility",
    "temp_c": "Temp",
    "ceiling_m": "Ceiling",
}

FLIGHT_CATEGORY_ORDER = ("VFR", "MVFR", "IFR", "LIFR")

WIND_TIER_SPEC = (
    ("<5 m/s Calm", -np.inf, 5.0),
    ("5-10 m/s Moderate", 5.0, 10.0),
    ("10-15 m/s Strong", 10.0, 15.0),
    (">=15 m/s Gale", 15.0, np.inf),
)

HUB_SET = frozenset(AIRPORT_TZ.keys())
IATA_TO_ICAO = {iata: info.icao for iata, info in HUB_REGISTRY.items()}
ICAO_PATTERN = re.compile(r"([A-Z0-9]{4})_\d+\.csv$")
MIN_CORRIDOR_FLIGHTS = 500
TOP_CORRIDORS = 30


def load_noaa_2024(noaa_dir: Path) -> pd.DataFrame:
    paths = sorted(glob.glob(str(noaa_dir / "*.csv")))
    if not paths:
        raise FileNotFoundError(f"No NOAA 2024 CSV files found in {noaa_dir}")

    frames = []
    for path in paths:
        match = ICAO_PATTERN.search(os.path.basename(path))
        if not match:
            continue
        raw = pd.read_csv(path, usecols=["DATE", "WND", "VIS", "TMP", "CIG"], dtype=str)
        raw["icao"] = match.group(1)
        frames.append(raw)

    weather = pd.concat(frames, ignore_index=True)
    observed_utc = pd.to_datetime(weather["DATE"], errors="coerce", utc=True)
    valid_ts = observed_utc.notna()
    weather = weather.loc[valid_ts].copy()
    weather["utc_hour"] = observed_utc.loc[valid_ts].dt.floor("h")

    wnd_raw = pd.to_numeric(weather["WND"].str.split(",").str[3], errors="coerce")
    vis_raw = pd.to_numeric(weather["VIS"].str.split(",").str[0], errors="coerce")
    tmp_raw = pd.to_numeric(weather["TMP"].str.extract(r"^([+-]?\d+)")[0], errors="coerce")
    cig_raw = pd.to_numeric(weather["CIG"].str.split(",").str[0], errors="coerce")

    weather["wind_speed_mps"] = np.where(wnd_raw >= 9999, np.nan, wnd_raw / 10.0).astype(np.float32)
    weather["visibility_m"] = np.where(vis_raw >= 999999, np.nan, vis_raw).astype(np.float32)
    weather["temp_c"] = np.where(np.abs(tmp_raw) >= 9999, np.nan, tmp_raw / 10.0).astype(np.float32)
    weather["ceiling_m"] = np.where(cig_raw.isna() | (cig_raw >= 99999), 22000.0, cig_raw).astype(np.float32)

    return (
        weather[["icao", "utc_hour", "wind_speed_mps", "visibility_m", "temp_c", "ceiling_m"]]
        .drop_duplicates(subset=["icao", "utc_hour"], keep="first")
        .reset_index(drop=True)
    )


def spark_dayofweek(dates: pd.Series) -> pd.Series:
    return (((dates.dt.dayofweek + 1) % 7) + 1).astype(np.int32)


def hhmm_to_local_ts(flight_dates: pd.Series, hhmm: pd.Series) -> pd.Series:
    hhmm_int = np.floor(hhmm.to_numpy(dtype=np.float64)).astype(np.int64)
    is_2400 = hhmm_int == 2400
    hours = np.where(is_2400, 0, hhmm_int // 100)
    minutes = np.where(is_2400, 0, hhmm_int % 100)
    valid = (hours >= 0) & (hours <= 23) & (minutes >= 0) & (minutes <= 59)
    offset_min = np.where(is_2400, 1440, hours * 60 + minutes)
    base = pd.to_datetime(flight_dates, format="%Y-%m-%d", errors="coerce")
    return (base + pd.to_timedelta(offset_min, unit="m")).where(valid)


def localize_to_utc(local_ts: pd.Series, airports: pd.Series) -> pd.Series:
    tz_series = airports.map(AIRPORT_TZ)
    out = pd.Series(pd.NaT, index=local_ts.index, dtype="datetime64[ns, UTC]")
    for tz_name in tz_series.dropna().unique():
        mask = (tz_series == tz_name) & local_ts.notna()
        if not mask.any():
            continue
        localized = local_ts.loc[mask].dt.tz_localize(
            ZoneInfo(tz_name),
            ambiguous=True,
            nonexistent=pd.Timedelta(hours=1),
        )
        out.loc[mask] = localized.dt.tz_convert("UTC")
    return out


def classify_flight_category(vis_m: np.ndarray, ceil_m: np.ndarray) -> np.ndarray:
    vis_mi = vis_m / 1609.34
    ceil_ft = ceil_m * 3.281
    conditions = [
        (vis_mi < 1.0) | (ceil_ft < 500.0),
        (vis_mi < 3.0) | (ceil_ft < 1000.0),
        (vis_mi <= 5.0) | (ceil_ft <= 3000.0),
    ]
    return np.select(conditions, ["LIFR", "IFR", "MVFR"], default="VFR")


def join_weather_snapshot(
    flights: pd.DataFrame,
    weather_indexed: pd.DataFrame,
    icao_col: str,
    hour_col: str,
    prefix: str,
    suffix: str = "",
) -> tuple[pd.DataFrame, np.ndarray]:
    keys = pd.MultiIndex.from_arrays([flights[icao_col], flights[hour_col]])
    matched = weather_indexed.reindex(keys)
    hit = matched["ceiling_m"].notna().to_numpy(dtype=bool)

    cols = {}
    for src_col, base_name in WX_SOURCE_MAP.items():
        col_name = f"{prefix}{base_name}{suffix}"
        vals = matched[src_col].to_numpy(dtype=np.float32, copy=True)
        vals = np.where(np.isnan(vals), np.float32(WX_FILL[base_name]), vals)
        cols[col_name] = vals

    return pd.DataFrame(cols, index=flights.index), hit


def process_bts_month(
    csv_path: str,
    weather_indexed: pd.DataFrame,
    lane_lookup: dict[tuple[str, str], float],
    lane_fallback: float,
) -> tuple[pd.DataFrame, int]:
    df = pd.read_csv(csv_path, usecols=BTS_USECOLS, low_memory=False)
    for col in ("CRSDepTime", "DepDelay", "WheelsOff", "CRSArrTime", "ArrDelay", "Cancelled", "Diverted", "Distance"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    mask = (
        (df["Cancelled"] == 0)
        & (df["Diverted"] == 0)
        & df["DepDelay"].notna()
        & df["ArrDelay"].notna()
        & df["WheelsOff"].notna()
        & df["CRSDepTime"].notna()
        & df["CRSArrTime"].notna()
        & df["Distance"].notna()
        & df["Origin"].isin(HUB_SET)
        & df["Dest"].isin(HUB_SET)
    )
    df = df.loc[mask].copy()
    if df.empty:
        return df, 0

    flight_dates = pd.to_datetime(df["FlightDate"], format="%Y-%m-%d", errors="coerce")
    df = df.loc[flight_dates.dt.year == 2024].copy()
    flight_dates = flight_dates.loc[df.index]

    df["DayOfWeek"] = spark_dayofweek(flight_dates)
    df["Month"] = flight_dates.dt.month.astype(np.int32)
    df["delta_delay"] = (df["ArrDelay"] - df["DepDelay"]).astype(np.float32)

    crs_dep_utc = localize_to_utc(hhmm_to_local_ts(df["FlightDate"], df["CRSDepTime"]), df["Origin"])
    wo_utc_raw = localize_to_utc(hhmm_to_local_ts(df["FlightDate"], df["WheelsOff"]), df["Origin"])
    arr_utc_raw = localize_to_utc(hhmm_to_local_ts(df["FlightDate"], df["CRSArrTime"]), df["Dest"])

    one_day = pd.Timedelta(days=1)
    one_hour = pd.Timedelta(hours=1)
    wheels_off_utc = wo_utc_raw.where(~(wo_utc_raw < (crs_dep_utc - one_hour)), wo_utc_raw + one_day)
    sched_arr_utc = arr_utc_raw.where(~(arr_utc_raw < crs_dep_utc), arr_utc_raw + one_day)

    valid_utc = wheels_off_utc.notna() & sched_arr_utc.notna()
    df = df.loc[valid_utc].copy()
    wheels_off_utc = wheels_off_utc.loc[valid_utc]
    sched_arr_utc = sched_arr_utc.loc[valid_utc]

    df["DepHourUTC"] = wheels_off_utc.dt.hour.astype(np.float32)
    df["ArrHourUTC"] = sched_arr_utc.dt.hour.astype(np.float32)
    df["wheels_off_hour_utc"] = wheels_off_utc.dt.floor("h")
    df["sched_arr_hour_utc"] = sched_arr_utc.dt.floor("h")
    df["origin_icao"] = df["Origin"].map(IATA_TO_ICAO)
    df["dest_icao"] = df["Dest"].map(IATA_TO_ICAO)

    orig_wx, orig_hit = join_weather_snapshot(df, weather_indexed, "origin_icao", "wheels_off_hour_utc", "Origin")
    dest_wx, dest_hit = join_weather_snapshot(df, weather_indexed, "dest_icao", "sched_arr_hour_utc", "Dest")
    takeoff_wx, takeoff_hit = join_weather_snapshot(
        df, weather_indexed, "dest_icao", "wheels_off_hour_utc", "Dest", suffix="_takeoff"
    )

    lane_vals = np.fromiter(
        (lane_lookup.get(pair, np.nan) for pair in zip(df["Origin"], df["Dest"])),
        dtype=np.float64,
        count=len(df),
    )
    missing_lanes = int(np.isnan(lane_vals).sum())
    lane_vals = np.where(np.isnan(lane_vals), lane_fallback, lane_vals).astype(np.float32)

    out = pd.DataFrame(
        {
            "Origin": df["Origin"].to_numpy(),
            "Dest": df["Dest"].to_numpy(),
            "Month": df["Month"].to_numpy(dtype=np.int32),
            "DayOfWeek": df["DayOfWeek"].to_numpy(dtype=np.int32),
            "DepDelay": df["DepDelay"].to_numpy(dtype=np.float32),
            "ArrDelay": df["ArrDelay"].to_numpy(dtype=np.float32),
            "delta_delay": df["delta_delay"].to_numpy(dtype=np.float32),
            "Distance": df["Distance"].to_numpy(dtype=np.float32),
            "DepHourUTC": df["DepHourUTC"].to_numpy(dtype=np.float32),
            "ArrHourUTC": df["ArrHourUTC"].to_numpy(dtype=np.float32),
            "LaneMeanDelay": lane_vals,
            "origin_wx_matched": orig_hit,
            "dest_wx_matched": dest_hit,
            "dest_wx_takeoff_matched": takeoff_hit,
            "flight_category": classify_flight_category(
                dest_wx["DestVisibility"].to_numpy(dtype=np.float32),
                dest_wx["DestCeiling"].to_numpy(dtype=np.float32),
            ),
        }
    )
    out = pd.concat([out, dest_wx.reset_index(drop=True), orig_wx.reset_index(drop=True), takeoff_wx.reset_index(drop=True)], axis=1)
    return out, missing_lanes


def summarize_operational_groups(df: pd.DataFrame, group_col: str, order: tuple[str, ...]) -> pd.DataFrame:
    total = len(df)
    rows = []
    for label in order:
        sub = df.loc[df[group_col] == label]
        n = len(sub)
        delta = sub["delta_delay"].to_numpy(dtype=np.float64)
        rows.append(
            {
                group_col: label,
                "n_flights": int(n),
                "share_pct": round(100.0 * n / total, 2) if total else 0.0,
                "mean_dep_delay": round(float(sub["DepDelay"].mean()), 3) if n else np.nan,
                "mean_arr_delay": round(float(sub["ArrDelay"].mean()), 3) if n else np.nan,
                "mean_delta_delay": round(float(delta.mean()), 3) if n else np.nan,
                "pct_early_gt_5": round(float((delta < -5.0).mean() * 100.0), 2) if n else np.nan,
                "pct_late_gt_15": round(float((delta > 15.0).mean() * 100.0), 2) if n else np.nan,
                "p90_delta_delay": round(float(np.percentile(delta, 90)), 3) if n else np.nan,
            }
        )
    return pd.DataFrame(rows)


def assign_wind_tier(wind_mps: np.ndarray) -> np.ndarray:
    conditions = [(wind_mps >= lo) & (wind_mps < hi) for _, lo, hi in WIND_TIER_SPEC]
    labels = [label for label, _, _ in WIND_TIER_SPEC]
    return np.select(conditions, labels, default=labels[-1])


def build_corridor_asymmetry(df: pd.DataFrame, lane_df: pd.DataFrame) -> pd.DataFrame:
    directed = (
        df.groupby(["Origin", "Dest"], observed=True)
        .agg(
            n=("delta_delay", "size"),
            mean_delta=("delta_delay", "mean"),
            distance_mi=("Distance", "mean"),
        )
        .reset_index()
        .merge(lane_df[["Origin", "Dest", "LaneMeanDelay"]], on=["Origin", "Dest"], how="left")
    )
    high_vol = directed.loc[directed["n"] >= MIN_CORRIDOR_FLIGHTS]
    paired = high_vol.merge(
        high_vol,
        left_on=["Origin", "Dest"],
        right_on=["Dest", "Origin"],
        suffixes=("_ab", "_ba"),
    )
    slower_dir_first = (paired["mean_delta_ab"] > paired["mean_delta_ba"]) | (
        (paired["mean_delta_ab"] == paired["mean_delta_ba"]) & (paired["Origin_ab"] < paired["Dest_ab"])
    )
    paired = paired.loc[slower_dir_first].copy()
    paired["abs_asymmetry_min"] = (paired["mean_delta_ab"] - paired["mean_delta_ba"]).abs()
    paired["distance_mi"] = 0.5 * (paired["distance_mi_ab"] + paired["distance_mi_ba"])

    top = paired.sort_values("abs_asymmetry_min", ascending=False).head(TOP_CORRIDORS)
    return pd.DataFrame(
        {
            "origin": top["Origin_ab"].to_numpy(),
            "dest": top["Dest_ab"].to_numpy(),
            "n_ab": top["n_ab"].to_numpy(dtype=np.int64),
            "mean_delta_ab": top["mean_delta_ab"].round(3).to_numpy(),
            "lane_mean_ab": top["LaneMeanDelay_ab"].round(3).to_numpy(),
            "n_ba": top["n_ba"].to_numpy(dtype=np.int64),
            "mean_delta_ba": top["mean_delta_ba"].round(3).to_numpy(),
            "lane_mean_ba": top["LaneMeanDelay_ba"].round(3).to_numpy(),
            "abs_asymmetry_min": top["abs_asymmetry_min"].round(3).to_numpy(),
            "distance_mi": top["distance_mi"].round(1).to_numpy(),
        }
    )


def sort_bts_paths(paths: list[str]) -> list[str]:
    def month_key(p: str) -> tuple[int, str]:
        m = re.search(r"_2024_(\d+)\.csv$", os.path.basename(p))
        return (int(m.group(1)) if m else 99, p)

    return sorted(paths, key=month_key)


def main() -> None:
    t0 = time.time()
    weather = load_noaa_2024(NOAA_DIR)
    weather_indexed = weather.set_index(["icao", "utc_hour"]).sort_index()
    print(f"[NOAA] Loaded {len(weather):,} deduplicated station-hours in {time.time() - t0:.1f}s")

    lane_df = pd.read_parquet(MODELS_DIR / "lane_mean.parquet")
    lane_fallback = float(lane_df["LaneMeanDelay"].mean())
    lane_lookup = dict(zip(zip(lane_df["Origin"], lane_df["Dest"]), lane_df["LaneMeanDelay"].astype(float)))
    print(f"[LANE] Loaded {len(lane_lookup):,} training lanes (overall mean={lane_fallback:.4f} min)")

    bts_paths = sort_bts_paths(glob.glob(str(BTS_DIR / "*2024*.csv")))
    if not bts_paths:
        raise FileNotFoundError(f"No 2024 BTS CSVs found in {BTS_DIR}")

    monthly_frames = []
    total_missing_lanes = 0
    for path in bts_paths:
        t_m = time.time()
        chunk, missing_lanes = process_bts_month(path, weather_indexed, lane_lookup, lane_fallback)
        total_missing_lanes += missing_lanes
        monthly_frames.append(chunk)
        print(f"[BTS] {os.path.basename(path)}: {len(chunk):,} flights ({time.time() - t_m:.1f}s)")

    features = pd.concat(monthly_frames, ignore_index=True)
    del monthly_frames

    for col in ("Origin", "Dest", "flight_category"):
        features[col] = features[col].astype("category")

    features.to_parquet(PARQUET_OUT, index=False, compression="zstd")
    parquet_mb = PARQUET_OUT.stat().st_size / (1024 * 1024)
    print(f"[PARQUET] Wrote {len(features):,} rows -> {PARQUET_OUT} ({parquet_mb:.1f} MB)")

    matched = features.loc[features["dest_wx_matched"]].copy()
    matched["wind_tier"] = assign_wind_tier(matched["DestWindSpeed"].to_numpy(dtype=np.float32))

    weather_regime = summarize_operational_groups(matched, "flight_category", FLIGHT_CATEGORY_ORDER)
    wind_tiers = summarize_operational_groups(matched, "wind_tier", tuple(lbl for lbl, _, _ in WIND_TIER_SPEC))
    corridors = build_corridor_asymmetry(features, lane_df)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    weather_regime.to_csv(MODELS_DIR / "weather_regime_insights.csv", index=False)
    wind_tiers.to_csv(MODELS_DIR / "wind_tier_insights.csv", index=False)
    corridors.to_csv(MODELS_DIR / "corridor_asymmetry.csv", index=False)

    metrics = json.loads((MODELS_DIR / "training_metrics.json").read_text())
    expected_n = int(metrics["val_count"])
    actual_n = len(features)
    rel_diff_pct = abs(actual_n - expected_n) / expected_n * 100.0
    delta64 = features["delta_delay"].to_numpy(dtype=np.float64)
    lane64 = features["LaneMeanDelay"].to_numpy(dtype=np.float64)
    b1_mae = float(np.mean(np.abs(delta64)))
    b1_rmse = float(np.sqrt(np.mean(delta64 ** 2)))
    b2_mae = float(np.mean(np.abs(lane64 - delta64)))
    b2_rmse = float(np.sqrt(np.mean((lane64 - delta64) ** 2)))

    print(
        f"\n[VERIFY] 2024 flights={actual_n:,} vs training_metrics val_count={expected_n:,} "
        f"(diff={actual_n - expected_n:+,}, {rel_diff_pct:.4f}%)"
    )
    print(
        f"[VERIFY] Weather match rates: origin={features['origin_wx_matched'].mean() * 100:.2f}%, "
        f"dest_arr={features['dest_wx_matched'].mean() * 100:.2f}%, "
        f"dest_takeoff={features['dest_wx_takeoff_matched'].mean() * 100:.2f}% | "
        f"missing_lane_flights={total_missing_lanes:,}"
    )
    print(
        f"[VERIFY] B1 MAE={b1_mae:.4f} (ref {metrics['b1_mae']:.4f}) RMSE={b1_rmse:.4f} (ref {metrics['b1_rmse']:.4f})"
    )
    print(
        f"[VERIFY] B2 MAE={b2_mae:.4f} (ref {metrics['b2_mae']:.4f}) RMSE={b2_rmse:.4f} (ref {metrics['b2_rmse']:.4f})"
    )
    assert rel_diff_pct <= 0.5, f"Flight count drift {rel_diff_pct:.4f}% exceeds 0.5%"
    assert parquet_mb < 150.0, f"Parquet size {parquet_mb:.1f} MB exceeds 150 MB"

    print("\n=== models/weather_regime_insights.csv ===")
    print(weather_regime.to_string(index=False))
    print("\n=== models/wind_tier_insights.csv ===")
    print(wind_tiers.to_string(index=False))
    print("\n=== models/corridor_asymmetry.csv (top 12) ===")
    print(corridors.head(12).to_string(index=False))
    print(f"\n[DONE] Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

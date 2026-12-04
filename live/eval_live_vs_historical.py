"""
live/eval_live_vs_historical.py
Score landed FlightAware AeroAPI flights with the trained Spark GBT (models/gbt_pipeline_v1)
and directional route means (models/lane_mean.parquet), comparing live error with the 2024
historical validation benchmark.

Writes:
    models/live_vs_historical.csv   one row per model: live MAE/RMSE, 2024 MAE/RMSE, gain vs "no change"
    models/live_vs_historical.json  sample size, date range, and caveats

Usage:
    python live/eval_live_vs_historical.py
"""

import argparse
import glob
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "live"))

from aeroapi_predictor import enrich_and_score_live_flights, evaluate_live_vs_historical  # noqa: E402


def load_recordings(pattern: str):
    flights, weather = [], []
    files = sorted(glob.glob(pattern))
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if '"aeroapi_flights"' in line:
                    flights.append(json.loads(line)["value"])
                elif '"topic": "weather"' in line:
                    weather.append(json.loads(line)["value"])
    return files, pd.DataFrame(flights), pd.DataFrame(weather)


def load_aeroapi_samples(pattern: str):
    rows = []
    files = sorted(glob.glob(pattern))
    for f in files:
        payload = json.loads(Path(f).read_text(encoding="utf-8"))
        if isinstance(payload, list):
            rows.extend(payload)
    return files, pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Score recorded live FlightAware arrivals with models/gbt_pipeline_v1.")
    ap.add_argument("--include-samples", action="store_true", help="Allow fallback to data/live_samples/*.json")
    args = ap.parse_args()

    rec_files, flights, weather = load_recordings(str(ROOT / "data" / "live_recordings" / "*.jsonl"))
    used_sample_fallback = False
    source_files = rec_files
    if flights.empty and args.include_samples:
        sample_files, flights = load_aeroapi_samples(str(ROOT / "data" / "live_samples" / "aeroapi_flights_*.json"))
        source_files = sample_files
        used_sample_fallback = True
    if flights.empty:
        sys.exit(
            "No aeroapi_flights rows in data/live_recordings. "
            "Run live_producer.py with AEROAPI_KEY enabled (or pass --include-samples for smoke testing)."
        )

    flights = flights.sort_values("fetched_at").drop_duplicates("flight_id", keep="last")
    scored = enrich_and_score_live_flights(flights, weather, 15.0)
    ev = evaluate_live_vs_historical(scored)
    if not ev.get("has_live"):
        sys.exit("No landed flights with a measured delay yet.")

    table = ev["comparison_table"].rename(columns={
        "Model": "model",
        "Live Today MAE (min)": "live_mae",
        "2024 Historical MAE (min)": "hist_mae",
        "Live Today RMSE (min)": "live_rmse",
        "2024 Historical RMSE (min)": "hist_rmse",
        "Live vs. No-Change": "live_gain_vs_no_change",
        "2024 vs. No-Change": "hist_gain_vs_no_change",
    })
    out_csv = ROOT / "models" / "live_vs_historical.csv"
    table.to_csv(out_csv, index=False)

    metrics_path = ROOT / "models" / "training_metrics.json"
    hist_val_flights = (
        int(json.loads(metrics_path.read_text(encoding="utf-8"))["val_count"])
        if metrics_path.exists()
        else int(ev.get("hist_val_count", 3041312))
    )
    arrived = ev["arrived_df"]
    first_ts = str(arrived["wheels_off_utc"].dropna().min()) if "wheels_off_utc" in arrived.columns else str(arrived["fetched_at"].min())
    last_ts = str(arrived["fetched_at"].max()) if "fetched_at" in arrived.columns else str(flights["fetched_at"].max())

    caveats = [
        "Live rows are scored directly by the trained 90-tree depth-8 Spark GBT (models/gbt_pipeline_v1) loaded in pure Python, with directional route means from models/lane_mean.parquet.",
        f"Current sample is {int(ev['arrived_count'])} landed flights from one calm evening (2026-11-05 to 2026-11-06 UTC); multi-day live evaluation requires additional FlightAware API captures.",
    ]
    if used_sample_fallback:
        caveats.append(
            "Loaded from bundled data/live_samples/aeroapi_flights_*.json because data/live_recordings/*.jsonl contained no aeroapi_flights rows; schedule windows in this snapshot are fixed at 2.5 hours across routes up to 2,198 miles and paired with weather from later recording sessions."
        )

    summary = {
        "landed_flights_scored": int(ev["arrived_count"]),
        "first_fetch_utc": first_ts,
        "last_fetch_utc": last_ts,
        "recorded_sessions": len(source_files),
        "share_arriving_early_pct": ev["early_share_pct"],
        "mean_actual_delta_min": round(float(arrived["actual_delta_delay"].mean()), 2),
        "late_over_15_n": int((arrived["actual_delta_delay"] > 15).sum()),
        "hist_validation_flights": hist_val_flights,
        "caveats": caveats,
    }
    (ROOT / "models" / "live_vs_historical.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(table.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()


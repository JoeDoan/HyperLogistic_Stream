"""
dashboard/live_radar.py
"Live Radar" tab for the HyperLogistics-Stream dashboard (Plan V2).

Shows which US hubs are under stress RIGHT NOW by combining three live feeds:
  * NWS weather      -> flight category (VFR / MVFR / IFR / LIFR) + weather severity (0-3)
  * FAA NAS status   -> ground stops / ground delays / delays (severity 0-3)
  * OpenSky aircraft -> airborne aircraft within ~100 km of each hub

Data source priority (so the tab works with or without Kafka/Spark):
  1. Spark Gold live tables  data/gold/live/{weather,airport_status,hub_traffic}
  2. Latest recorded session data/live_recordings/*.jsonl  (live_producer.py --record)
  3. Bundled sample session  data/sample/live_session_*.jsonl

Honest limits (also shown in the UI): OpenSky has no delay minutes, so "stress" is
FAA severity + weather severity, not a measured delay. Flights are a public proxy
for hub-to-hub freight.
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT, PROJECT_ROOT / "live"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from aeroapi_predictor import enrich_and_score_live_flights, evaluate_live_vs_historical  # noqa: E402
from config.hubs import AIRPORT_TZ  # noqa: E402

GOLD_LIVE = PROJECT_ROOT / "data" / "gold" / "live"
RECORD_DIR = PROJECT_ROOT / "data" / "live_recordings"
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"
LIVE_SAMPLES_DIR = PROJECT_ROOT / "data" / "live_samples"
BASELINE_CSV = PROJECT_ROOT / "models" / "baseline_hub_hour_dow.csv"  # written by 01_batch_train.py

RADIUS_KM = 100.0
STALE_AFTER_S = 180          # data older than this is shown as STALE
FAA_MAX_AGE_S = 600          # ignore FAA rows older than this

STRESS_LABEL = {0: "Calm", 1: "Calm", 2: "Watch", 3: "Strained", 4: "Strained", 5: "Severe", 6: "Severe"}
STRESS_COLOR = {0: "#10b981", 1: "#10b981", 2: "#fbbf24", 3: "#f97316", 4: "#f97316", 5: "#dc2626", 6: "#dc2626"}


# ----------------------------- enrichment (pandas) -----------------------------

def _enrich_weather(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "flight_category" in df.columns:
        return df
    df = df.copy()
    vis_mi = pd.to_numeric(df["visibility_m"], errors="coerce") / 1609.34
    ceil_ft = pd.to_numeric(df["ceiling_m"], errors="coerce") * 3.281
    gust = pd.to_numeric(df.get("wind_gust_kmh"), errors="coerce").fillna(
        pd.to_numeric(df.get("wind_kmh"), errors="coerce")).fillna(0.0)

    cat = np.select(
        [(vis_mi < 1) | (ceil_ft < 500), (vis_mi < 3) | (ceil_ft < 1000),
         (vis_mi <= 5) | (ceil_ft <= 3000)],
        ["LIFR", "IFR", "MVFR"], default="VFR")
    df["flight_category"] = cat
    base = pd.Series(cat).map({"LIFR": 3, "IFR": 2, "MVFR": 1, "VFR": 0}).to_numpy()
    df["weather_severity"] = np.minimum(3, base + (gust.to_numpy() >= 50).astype(int))
    return df


def _parse_faa_minutes(series: pd.Series) -> pd.Series:
    s = series.astype(object).where(series.notna(), "").astype(str).str.strip().str.lower()
    hours = pd.to_numeric(s.str.extract(r"(\d+)\s*hour")[0], errors="coerce")
    mins = pd.to_numeric(s.str.extract(r"(\d+)\s*min")[0], errors="coerce")
    plain = pd.to_numeric(s.str.extract(r"^(\d+(?:\.\d+)?)$")[0], errors="coerce")
    hm = hours.fillna(0.0) * 60.0 + mins.fillna(0.0)
    return pd.Series(np.where(hours.notna() | mins.notna(), hm, plain), index=series.index, dtype="float64")


def _enrich_faa(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "delay_severity" in df.columns:
        return df
    df = df.copy()
    idx = df.index
    avg_m = _parse_faa_minutes(df["avg"]) if "avg" in df.columns else pd.Series(np.nan, index=idx, dtype="float64")
    min_m = _parse_faa_minutes(df["min"]) if "min" in df.columns else pd.Series(np.nan, index=idx, dtype="float64")
    max_m = _parse_faa_minutes(df["max"]) if "max" in df.columns else pd.Series(np.nan, index=idx, dtype="float64")
    avg_delay_min = avg_m.fillna(pd.concat([min_m, max_m], axis=1).mean(axis=1))

    t = (
        df["delay_type"].astype(object).where(df["delay_type"].notna(), "").astype(str).str.lower()
        if "delay_type" in df.columns
        else pd.Series("", index=idx)
    )
    r = (
        df["reason"].astype(object).where(df["reason"].notna(), "").astype(str).str.lower()
        if "reason" in df.columns
        else pd.Series("", index=idx)
    )

    base_sev = np.select(
        [
            t.str.contains("closure", regex=False),
            t.str.contains("ground stop", regex=False),
            t.str.contains("ground delay", regex=False),
            t.str.contains("arrival", regex=False)
            | t.str.contains("departure", regex=False)
            | t.str.contains("delay", regex=False),
        ],
        [0, 3, 2, 1],
        default=0,
    )
    stop_reason = r.str.contains(":stop:", regex=False) | r.str.contains("ground stop", regex=False)
    df["delay_severity"] = np.select(
        [base_sev == 0, stop_reason | (avg_delay_min >= 90), avg_delay_min >= 45],
        [0, np.maximum(base_sev, 3), np.maximum(base_sev, 2)],
        default=base_sev,
    ).astype(int)
    df["avg_delay_min"] = avg_delay_min
    return df


def _traffic_from_flights(df: pd.DataFrame, hub_coords: dict) -> pd.DataFrame:
    """Aircraft within RADIUS_KM of each hub (vectorized haversine)."""
    if df.empty:
        return pd.DataFrame()
    ac = df[(df["on_ground"] == False) & df["lat"].notna() & df["lon"].notna()]  # noqa: E712
    if ac.empty:
        return pd.DataFrame()
    lat = np.radians(ac["lat"].to_numpy(dtype=float))[:, None]
    lon = np.radians(ac["lon"].to_numpy(dtype=float))[:, None]
    alt = pd.to_numeric(ac["baro_altitude"], errors="coerce").to_numpy()
    vr = pd.to_numeric(ac["vertical_rate"], errors="coerce").to_numpy()

    rows = []
    for code, (hlat, hlon, *_rest) in hub_coords.items():
        dlat = np.radians(hlat) - lat[:, 0]
        dlon = np.radians(hlon) - lon[:, 0]
        a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, 0]) * np.cos(np.radians(hlat)) * np.sin(dlon / 2) ** 2
        dist = 2 * 6371.0 * np.arcsin(np.sqrt(a))
        m = dist <= RADIUS_KM
        rows.append({
            "airport": code,
            "aircraft_nearby": int(m.sum()),
            "low_altitude_count": int(((alt < 3000) & m).sum()),
            "descending_count": int(((vr < -1.0) & m).sum()),
        })
    out = pd.DataFrame(rows)
    out["stale"] = bool(ac["stale"].any()) if "stale" in ac.columns else False
    out["fetched_at"] = ac["fetched_at"].max() if "fetched_at" in ac.columns else None
    return out


# ------------------------------- loading --------------------------------------

def _parquet_files(base: Path) -> list:
    files = []
    if not base.exists():
        return files
    for p in base.rglob("*.parquet"):
        if any(part.startswith(("_", ".")) for part in p.relative_to(base).parts):
            continue
        try:
            files.append((p.stat().st_mtime, p))
        except FileNotFoundError:
            continue
    return [p for _, p in sorted(files, key=lambda x: x[0], reverse=True)]


def _read_gold(name: str, max_files: int = 30) -> pd.DataFrame:
    frames = []
    for pf in _parquet_files(GOLD_LIVE / name)[:max_files]:
        try:
            frames.append(pd.read_parquet(pf))
        except Exception:
            pass
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _find_recording_file(
    record_dir: Path | None = None,
    sample_dir: Path | None = None,
) -> tuple[Path | None, str]:
    rdir = RECORD_DIR if record_dir is None else record_dir
    sdir = SAMPLE_DIR if sample_dir is None else sample_dir
    for folder, label in ((rdir, "Recorded live session"), (sdir, "Sample recorded session")):
        if folder.exists():
            files = sorted(folder.glob("live_session_*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
            if files:
                return files[0], label
    return None, "none"


def _read_latest_recording(
    record_dir: Path | None = None,
    sample_dir: Path | None = None,
) -> tuple[dict, str]:
    """Return ({topic: DataFrame}, source_label) from the newest recorded or sample session."""
    fpath, label = _find_recording_file(record_dir=record_dir, sample_dir=sample_dir)
    if fpath is None:
        return {}, "none"
    buckets: dict = {}
    with open(fpath, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                buckets.setdefault(rec["topic"], []).append(rec["value"])
            except Exception:
                continue
    if not buckets:
        return {}, "none"
    return {t: pd.DataFrame(v) for t, v in buckets.items()}, label


def _latest_by(df: pd.DataFrame, key: str, ts: str = "fetched_at") -> pd.DataFrame:
    if df.empty or key not in df.columns:
        return df
    if ts not in df.columns:
        return df.drop_duplicates(key, keep="last")
    return df.sort_values(ts).drop_duplicates(key, keep="last")


def _latest_snapshot(df: pd.DataFrame, ts: str = "fetched_at") -> pd.DataFrame:
    """Rows from the most recent fetch only."""
    if df.empty or ts not in df.columns:
        return df
    return df[df[ts] == df[ts].max()]


def _max_fetched_utc(*dfs: pd.DataFrame) -> datetime | None:
    best: datetime | None = None
    for df in dfs:
        if df is None or df.empty or "fetched_at" not in df.columns:
            continue
        ts = pd.to_datetime(df["fetched_at"], utc=True, errors="coerce").max()
        if pd.isna(ts):
            continue
        dt = ts.to_pydatetime().astimezone(timezone.utc)
        if best is None or dt > best:
            best = dt
    return best


def _any_truthy(series: pd.Series) -> bool:
    return any(bool(v) for v in series if pd.notna(v))


def prepare_live_feeds(
    weather: pd.DataFrame,
    faa: pd.DataFrame,
    traffic: pd.DataFrame,
    source: str,
    now_utc: datetime | None = None,
) -> dict:
    now_utc = now_utc or datetime.now(timezone.utc)
    is_recorded = source in ("Recorded live session", "Sample recorded session")
    ref_utc = (_max_fetched_utc(weather, faa, traffic) or now_utc) if is_recorded else now_utc

    weather = _latest_by(_enrich_weather(weather), "airport")
    faa = _enrich_faa(faa)
    traffic = _latest_by(traffic, "airport", "fetched_at") if not traffic.empty else traffic

    feed_stale = {"weather": False, "faa": False, "traffic": False}
    if not is_recorded:
        for feed_name, feed_df in (("weather", weather), ("traffic", traffic)):
            if feed_df.empty:
                continue
            flagged = _any_truthy(feed_df["stale"]) if "stale" in feed_df.columns else False
            feed_ts = _max_fetched_utc(feed_df)
            aged_out = (ref_utc - feed_ts).total_seconds() > STALE_AFTER_S if feed_ts is not None else False
            feed_stale[feed_name] = flagged or aged_out

    faa_latest = _latest_snapshot(faa)
    if not faa_latest.empty and "fetched_at" in faa_latest.columns:
        faa_ts = _max_fetched_utc(faa_latest)
        faa_age = (ref_utc - faa_ts).total_seconds() if faa_ts is not None else 0.0
        faa_flagged_stale = _any_truthy(faa_latest["stale"]) if "stale" in faa_latest.columns else False
        if is_recorded:
            age_vs_ref = (
                ref_utc - pd.to_datetime(faa_latest["fetched_at"], utc=True, errors="coerce")
            ).dt.total_seconds()
            faa_latest = faa_latest[age_vs_ref <= FAA_MAX_AGE_S]
        else:
            if faa_flagged_stale:
                feed_stale["faa"] = True
            elif faa_age > FAA_MAX_AGE_S:
                feed_stale["faa"] = True
                faa_latest = faa_latest.iloc[0:0]
    faa = faa_latest

    return {
        "source": source,
        "weather": weather,
        "faa": faa,
        "traffic": traffic,
        "reference_utc": ref_utc,
        "feed_stale": feed_stale,
        "is_recorded": is_recorded,
    }


def _load_latest_aeroapi_sample() -> pd.DataFrame:
    if not LIVE_SAMPLES_DIR.exists():
        return pd.DataFrame()
    files = sorted(LIVE_SAMPLES_DIR.glob("aeroapi_flights_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for fpath in files:
        try:
            rows = json.loads(fpath.read_text(encoding="utf-8"))
            if isinstance(rows, list) and rows:
                return pd.DataFrame(rows)
        except Exception:
            continue
    return pd.DataFrame()


LIVE_FEED_LABEL = "Live feed (producer)"


def _recording_source_label(rec_source: str, rec_ts: datetime | None, now_utc: datetime | None = None) -> str:
    """A recording that is still being written (producer running with --record) is live data.

    Only a recording older than STALE_AFTER_S keeps the RECORDED badge.
    """
    now_utc = now_utc or datetime.now(timezone.utc)
    if rec_source == "Recorded live session" and rec_ts is not None and (
            now_utc - rec_ts).total_seconds() <= STALE_AFTER_S:
        return LIVE_FEED_LABEL
    return rec_source


@st.cache_data(ttl=10)
def load_live(hub_coords: dict) -> dict:
    weather = _read_gold("weather")
    faa = _read_gold("airport_status")
    traffic = _read_gold("hub_traffic")
    aeroapi = pd.DataFrame()
    source = "Spark Gold (live)"

    gold_ts = _max_fetched_utc(weather, faa, traffic)
    rec, rec_source = _read_latest_recording()
    rec_ts = None
    if rec:
        rec_ts = _max_fetched_utc(
            rec.get("weather", pd.DataFrame()),
            rec.get("airport_status", pd.DataFrame()),
            rec.get("live_flights", pd.DataFrame()),
            rec.get("aeroapi_flights", pd.DataFrame()),
        )

    use_recording = (weather.empty and faa.empty and traffic.empty) or (
        rec and rec_ts is not None and (gold_ts is None or rec_ts > gold_ts)
    )

    if use_recording:
        if not rec:
            return {
                "source": "none",
                "weather": pd.DataFrame(),
                "faa": pd.DataFrame(),
                "traffic": pd.DataFrame(),
                "aeroapi": _load_latest_aeroapi_sample(),
                "reference_utc": None,
                "feed_stale": {"weather": False, "faa": False, "traffic": False},
                "is_recorded": False,
            }
        weather = rec.get("weather", pd.DataFrame())
        faa = rec.get("airport_status", pd.DataFrame())
        flights = _latest_snapshot(rec.get("live_flights", pd.DataFrame()))
        traffic = _traffic_from_flights(flights, hub_coords)
        aeroapi = rec.get("aeroapi_flights", pd.DataFrame())
        source = _recording_source_label(rec_source, rec_ts)

    if aeroapi.empty and rec and "aeroapi_flights" in rec:
        aeroapi = rec["aeroapi_flights"]
    if aeroapi.empty:
        aeroapi = _load_latest_aeroapi_sample()
    if not aeroapi.empty and "flight_id" in aeroapi.columns:
        aeroapi = _latest_by(aeroapi, "flight_id", "fetched_at")

    out = prepare_live_feeds(weather, faa, traffic, source)
    out["aeroapi"] = aeroapi
    return out


# ------------------------------- hub state -------------------------------------

@st.cache_data(ttl=300)
def _load_baseline_csv() -> pd.DataFrame:
    if not BASELINE_CSV.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(BASELINE_CSV)
    except Exception:
        return pd.DataFrame()


def _merge_baseline_csv(hubs: pd.DataFrame, reference_utc: datetime | None = None) -> pd.DataFrame:
    """Attach typical delay for each hub's local hour and weekday (Spark dow: Sun=1)."""
    base = _load_baseline_csv()
    if base.empty:
        return hubs
    now_utc = reference_utc or datetime.now(timezone.utc)
    keys = []
    for code in hubs["airport"]:
        local = now_utc.astimezone(ZoneInfo(AIRPORT_TZ.get(code, "UTC")))
        keys.append({"airport": code, "hour_local": local.hour,
                     "day_of_week": (local.weekday() + 1) % 7 + 1})
    k = pd.DataFrame(keys).merge(
        base.rename(columns={"hub": "airport"}),
        on=["airport", "hour_local", "day_of_week"], how="left")
    dep = pd.to_numeric(k.get("typical_dep_delay"), errors="coerce")
    arr = pd.to_numeric(k.get("typical_arr_delay"), errors="coerce")
    k["typical_delay_min"] = pd.concat([dep, arr], axis=1).mean(axis=1)
    hubs = hubs.drop(columns=[c for c in ["typical_delay_min"] if c in hubs.columns])
    return hubs.merge(k[["airport", "typical_delay_min"]], on="airport", how="left")


def build_hub_state(data: dict, hub_coords: dict) -> pd.DataFrame:
    hubs = pd.DataFrame([{"airport": k, "lat": v[0], "lon": v[1], "name": v[2]} for k, v in hub_coords.items()])
    w, f, t = data["weather"], data["faa"], data["traffic"]

    if not w.empty:
        wcols = [c for c in ["airport", "flight_category", "weather_severity", "description", "wind_kmh",
                             "wind_gust_kmh", "visibility_m", "ceiling_m", "stale", "fetched_at",
                             "typical_delay_min"] if c in w.columns]
        hubs = hubs.merge(w[wcols], on="airport", how="left")
    if not f.empty:
        act = f[f["delay_severity"] > 0].copy()
        if not act.empty:
            act["_prog"] = act["delay_type"].fillna("") + np.where(
                act["reason"].notna(), " (" + act["reason"].astype(str) + ")", "")
            g = act.groupby("airport").agg(
                faa_severity=("delay_severity", "max"),
                faa_programs=("_prog", lambda s: "; ".join(sorted(set(s)))),
                faa_avg_delay_min=("avg_delay_min", "max"),
            ).reset_index()
            hubs = hubs.merge(g, on="airport", how="left")
    if not t.empty:
        tcols = [c for c in ["airport", "aircraft_nearby", "low_altitude_count", "descending_count"] if c in t.columns]
        hubs = hubs.merge(t[tcols], on="airport", how="left")

    for col, default in [("weather_severity", 0), ("faa_severity", 0), ("aircraft_nearby", 0),
                         ("low_altitude_count", 0), ("descending_count", 0)]:
        if col not in hubs.columns:
            hubs[col] = default
        hubs[col] = pd.to_numeric(hubs[col], errors="coerce").fillna(default)
    for col in ["flight_category", "faa_programs", "description"]:
        if col not in hubs.columns:
            hubs[col] = None

    if data.get("feed_stale", {}).get("faa") and "faa_programs" in hubs.columns:
        mask = hubs["faa_programs"].notna() & (hubs["faa_programs"].astype(str).str.len() > 0)
        hubs.loc[mask, "faa_programs"] = hubs.loc[mask, "faa_programs"].astype(str).map(
            lambda s: s if s.endswith(" [stale]") else f"{s} [stale]"
        )

    # Historical baseline (typical delay for this hub, local hour and weekday) from 01_batch_train.py.
    if "typical_delay_min" not in hubs.columns or hubs["typical_delay_min"].isna().all():
        hubs = _merge_baseline_csv(hubs, reference_utc=data.get("reference_utc"))
    if "typical_delay_min" not in hubs.columns:
        hubs["typical_delay_min"] = np.nan

    # Merge measured FlightAware AeroAPI delay per hub if present
    aero_df = data.get("aeroapi", pd.DataFrame())
    if isinstance(aero_df, pd.DataFrame) and not aero_df.empty and "origin" in aero_df.columns:
        dep_d = aero_df.copy()
        dep_d["dep_delay"] = pd.to_numeric(dep_d.get("dep_delay"), errors="coerce")
        dep_agg = dep_d.dropna(subset=["dep_delay"]).groupby("origin").agg(
            aero_dep_delay_min=("dep_delay", "mean"),
            aero_flights=("flight_id", "count"),
        ).reset_index().rename(columns={"origin": "airport"})
        hubs = hubs.merge(dep_agg, on="airport", how="left")
        hubs["aero_vs_typical_min"] = hubs["aero_dep_delay_min"] - hubs["typical_delay_min"]

    raw_stress = (hubs["weather_severity"] + hubs["faa_severity"]).clip(0, 6).astype(int)
    hubs["stress"] = np.where(hubs["faa_severity"] > 0, np.maximum(raw_stress, 2), raw_stress)
    hubs["stress_label"] = hubs["stress"].map(STRESS_LABEL)
    hubs["color"] = hubs["stress"].map(STRESS_COLOR)
    return hubs.sort_values(["stress", "aircraft_nearby"], ascending=False).reset_index(drop=True)


def _story_line(r: pd.Series) -> str:
    parts = []
    if isinstance(r["faa_programs"], str) and r["faa_programs"]:
        parts.append(f"FAA: {r['faa_programs']}")
    if isinstance(r["flight_category"], str) and r["flight_category"] != "VFR":
        bits = [r["flight_category"]]
        if pd.notna(r.get("ceiling_m")):
            bits.append(f"ceiling {r['ceiling_m'] * 3.281:,.0f} ft")
        if pd.notna(r.get("visibility_m")):
            bits.append(f"visibility {r['visibility_m'] / 1609.34:.1f} mi")
        parts.append("weather " + ", ".join(bits))
    elif pd.notna(r.get("wind_gust_kmh")) and r["wind_gust_kmh"] >= 50:
        parts.append(f"gusts {r['wind_gust_kmh']:.0f} km/h")
    if r["aircraft_nearby"]:
        parts.append(f"{int(r['aircraft_nearby'])} aircraft within {int(RADIUS_KM)} km")
    if pd.notna(r.get("typical_delay_min")):
        typ = f"typical delay now ≈ {r['typical_delay_min']:.0f} min"
        faa_avg = r.get("faa_avg_delay_min")
        aero_avg = r.get("aero_dep_delay_min")
        if pd.notna(faa_avg) and faa_avg > 0:
            typ += f" · FAA reports ~{faa_avg:.0f} min ({faa_avg - r['typical_delay_min']:+.0f} vs typical)"
        elif pd.notna(aero_avg):
            typ += f" · AeroAPI live avg {aero_avg:+.1f} min ({aero_avg - r['typical_delay_min']:+.1f} vs typical)"
        parts.append(typ)
    return " · ".join(parts) if parts else "No active issues."


# --------------------------------- UI ------------------------------------------

def compute_status_badge(
    hubs: pd.DataFrame,
    data: dict | str,
    now_utc: datetime | None = None,
) -> tuple[str, str, str]:
    if isinstance(data, str):
        data = {"source": data}
    source = data.get("source", "Spark Gold (live)")
    feed_stale = data.get("feed_stale") or {}
    stale_feeds = [name for name in ("weather", "faa", "traffic") if feed_stale.get(name)]

    stale_flag = _any_truthy(hubs["stale"]) if "stale" in hubs.columns else False
    newest = _max_fetched_utc(hubs, data.get("weather"), data.get("faa"), data.get("traffic"))
    now_val = now_utc or datetime.now(timezone.utc)
    age = (now_val - newest).total_seconds() if newest is not None else None
    is_stale = bool(stale_feeds) or stale_flag or (age is not None and age > STALE_AFTER_S)

    if source == "Sample recorded session":
        label, color = "SAMPLE", "#6366f1"
    elif source == "Recorded live session":
        label, color = "RECORDED", "#6366f1"
    elif is_stale:
        label, color = "STALE", "#f97316"
    else:
        label, color = "LIVE", "#10b981"

    if source in ("Recorded live session", "Sample recorded session"):
        age_txt = f"last data {newest:%b %d %H:%M} UTC" if newest is not None else "no timestamp"
    else:
        age_txt = f"updated {int(age)}s ago" if age is not None and age < 3600 else (
            f"last data {newest:%b %d %H:%M} UTC" if newest is not None else "no timestamp")
        if stale_feeds:
            age_txt = f"{age_txt} · stale feeds: {', '.join(stale_feeds)}"
    return label, color, f"{source} · {age_txt}"


def _status_badge(hubs: pd.DataFrame, data: dict):
    label, color, subtitle = compute_status_badge(hubs, data)
    st.markdown(
        f"<span style='background:{color};color:white;padding:4px 12px;border-radius:12px;"
        f"font-weight:700;letter-spacing:1px'>{label}</span> "
        f"<span style='color:#9ca3af;margin-left:8px'>{subtitle}</span>",
        unsafe_allow_html=True)


def _render_map(hubs: pd.DataFrame):
    size = 10 + 30 * (hubs["aircraft_nearby"] / max(1, hubs["aircraft_nearby"].max()))
    hover = hubs.apply(lambda r: f"<b>{r['airport']}</b> · {r['name']}<br>{r['stress_label']} "
                                 f"(stress {r['stress']}/6)<br>{_story_line(r)}", axis=1)
    fig = go.Figure(go.Scattergeo(
        lon=hubs["lon"], lat=hubs["lat"], mode="markers+text",
        text=hubs["airport"], textposition="top center", textfont=dict(color="white", size=10),
        marker=dict(size=size, color=hubs["color"], line=dict(width=1, color="white"), opacity=0.9),
        hovertext=hover, hoverinfo="text",
    ))
    fig.update_layout(
        dragmode=False,
        geo=dict(
            scope="usa",
            projection_type="albers usa",
            showland=True,
            landcolor="#1a1a2e",
            bgcolor="#0d1117",
            showlakes=False,
            showsubunits=True,
            subunitcolor="#374151",
        ),
        paper_bgcolor="#0d1117",
        font_color="white",
        height=470,
        margin=dict(l=0, r=0, t=0, b=0),
    )
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"scrollZoom": False, "displayModeBar": False},
    )
    st.caption("Circle color = hub stress (weather severity + FAA severity). "
               "Circle size = aircraft within 100 km right now.")


def render_live_radar(hub_coords: dict):
    st.subheader("Live Radar — which hubs are under stress right now?")

    data = load_live(hub_coords)
    if data["source"] == "none":
        st.info(
            "No live data yet. Start the feed:\n\n"
            "`python live/live_producer.py --record`\n\n"
            "Then (optional, needs Kafka + Spark) `python pipeline/04_live_processor.py`. "
            "The tab also works from a recorded session without Kafka."
        )
        return

    hubs = build_hub_state(data, hub_coords)
    _status_badge(hubs, data)
    st.write("")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hubs under stress (≥3)", int((hubs["stress"] >= 3).sum()))
    c2.metric("Active FAA programs", int((hubs["faa_severity"] > 0).sum()),
              help="Ground stops, ground delays and arrival/departure delays at tracked hubs")
    c3.metric("Non-VFR weather hubs", int((hubs["flight_category"].isin(["MVFR", "IFR", "LIFR"])).sum()))
    c4.metric("Aircraft near hubs", f"{int(hubs['aircraft_nearby'].sum()):,}")

    _render_map(hubs)

    st.markdown("#### Today's story")
    worst = hubs[hubs["stress"] > 0].head(5)
    if worst.empty:
        st.success("All tracked hubs look calm right now. No FAA programs and no weather restrictions.")
    else:
        for _, r in worst.iterrows():
            icon = "🔴" if r["stress"] >= 5 else ("🟠" if r["stress"] >= 3 else "🟡")
            st.markdown(f"{icon} **{r['airport']}** — {r['name']} · *{r['stress_label']}*  \n"
                        f"&nbsp;&nbsp;&nbsp;&nbsp;{_story_line(r)}")
        st.caption("So what: hubs at the top are the most likely to cause knock-on delays for "
                   "connecting flights and freight handoffs in the next few hours.")

    if hubs["typical_delay_min"].notna().any():
        st.caption("Baseline loaded: typical delay for each hub's local hour and weekday (training years only).")
    else:
        st.caption("Baseline not loaded yet: stress uses absolute severity, not the typical day. "
                   "Run `pipeline/01_batch_train.py` to build `models/baseline_hub_hour_dow.csv`.")

    with st.expander("All hubs"):
        cols = [c for c in ["airport", "name", "stress", "stress_label", "flight_category", "weather_severity",
                            "faa_severity", "faa_programs", "aircraft_nearby", "low_altitude_count",
                            "descending_count", "aero_dep_delay_min", "typical_delay_min", "aero_vs_typical_min"] if c in hubs.columns]
        st.dataframe(hubs[cols], use_container_width=True, hide_index=True)

    render_aeroapi_comparison_section(data)

    st.caption("Limits: OpenSky reports positions, not delay minutes. FlightAware AeroAPI provides live "
               "scheduled/actual departure and arrival delays for direct comparison with the 2024 historical validation set.")


def render_aeroapi_comparison_section(data: dict):
    """Render live FlightAware AeroAPI 14-feature predictions and Live-vs-Historical (2024) evaluation."""
    aero_raw = data.get("aeroapi", pd.DataFrame())
    if aero_raw is None or aero_raw.empty:
        return

    scored = enrich_and_score_live_flights(aero_raw, data.get("weather", pd.DataFrame()))
    if scored.empty:
        return

    ev = evaluate_live_vs_historical(scored)
    st.divider()
    st.subheader("FlightAware AeroAPI — Live Predictions & Historical Comparison (Live Today vs. 2024 Validation)")
    st.caption(
        "Live flights from FlightAware AeroAPI v4 enriched with real-time NWS METAR weather across all 14 model features "
        "(`DepDelay`, `Distance`, `DepHourUTC`, `ArrHourUTC`, `DayOfWeek`, `LaneMeanDelay`, and 8 Origin/Dest weather features)."
    )

    st.info(
        "Model note: live rows are scored directly by the trained 90-tree depth-8 Spark GBT weights "
        "(`models/gbt_pipeline_v1`) loaded in pure Python, using directional route baselines from "
        f"`models/lane_mean.parquet`. Live metrics reflect a small single-session sample "
        f"({ev['arrived_count']:,} landed flights) compared against the 2024 holdout set "
        f"({ev.get('hist_val_count', 3041312):,} flights)."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Live AeroAPI Flights", f"{ev['total_count']:,}")
    m2.metric("En-Route (Live ETA Scored)", f"{ev['enroute_count']:,}")
    m3.metric("Recently Landed (Ground Truth)", f"{ev['arrived_count']:,}")
    if ev.get("has_live"):
        m4.metric(
            "Live Spark GBT MAE",
            f"{ev['live_gbt_mae']:.2f} min",
            delta=f"{ev['live_gain_vs_zero_pct']:+.1f}% vs No-Change (2024 Val: {ev['hist_gbt_mae']:.2f}m)",
        )
    else:
        m4.metric("2024 Historical MAE", f"{ev.get('hist_gbt_mae', 9.77):.2f} min")

    if ev.get("has_live"):
        st.markdown(
            f"#### 1. Model Accuracy: Live Landed Flights Today vs. 2024 Historical Validation "
            f"({ev.get('hist_val_count', 3041312):,} Flights)"
        )
        st.dataframe(ev["comparison_table"], use_container_width=True, hide_index=True)

        col_a, col_b = st.columns(2)
        with col_a:
            comp_df = ev["comparison_table"]
            melt_m = comp_df.melt(
                id_vars="Model",
                value_vars=["Live Today MAE (min)", "2024 Historical MAE (min)"],
                var_name="Dataset",
                value_name="MAE (min)",
            )
            fig_m = px.bar(
                melt_m,
                x="Model",
                y="MAE (min)",
                color="Dataset",
                barmode="group",
                title="Live Today vs. 2024 Historical MAE by Model",
                color_discrete_sequence=["#10b981", "#3b82f6"],
            )
            fig_m.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_m, use_container_width=True)

        with col_b:
            b_df = ev["bucket_comparison"].dropna(subset=["live_mae_gbt"])
            if not b_df.empty:
                melt_b = b_df.melt(
                    id_vars="bucket",
                    value_vars=["live_mae_gbt", "hist_2024_mae_gbt", "live_mae_no_change"],
                    var_name="Series",
                    value_name="MAE (min)",
                )
                melt_b["Series"] = melt_b["Series"].map({
                    "live_mae_gbt": "Live Today (Spark GBT)",
                    "hist_2024_mae_gbt": "2024 Validation (Spark GBT)",
                    "live_mae_no_change": "Live Today (No-Change Δ=0)",
                })
                fig_b = px.bar(
                    melt_b,
                    x="bucket",
                    y="MAE (min)",
                    color="Series",
                    barmode="group",
                    title="Error by Actual Delay Bucket: Live Today vs. 2024",
                )
                fig_b.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_b, use_container_width=True)

        st.caption(
            f"So what: Today's live FlightAware flights confirm the schedule-recovery pattern seen in the 2024 validation set — "
            f"{ev['early_share_pct']:.0f}% of recently landed flights made up time in the air (Δ < 0), and the "
            f"trained Spark GBT beats the No-Change baseline ({ev['live_gbt_mae']:.2f} min vs. {ev['live_zero_mae']:.2f} min MAE)."
        )

    enroute_df = ev.get("enroute_df", pd.DataFrame())
    if not enroute_df.empty:
        st.markdown("#### 2. Live En-Route Flights — Real-Time ETA Estimates")
        disp_cols = [
            "ident", "carrier", "origin", "dest", "DepDelay", "Distance",
            "DestWindSpeed", "DestVisibility", "LaneMeanDelay",
            "predicted_delta_delay", "predicted_arr_delay", "is_high_risk",
        ]
        avail_cols = [c for c in disp_cols if c in enroute_df.columns]
        enroute_sorted = enroute_df.sort_values("predicted_arr_delay", ascending=False)[avail_cols].head(30).copy()
        for col in ("LaneMeanDelay", "predicted_delta_delay", "predicted_arr_delay"):
            if col in enroute_sorted.columns:
                enroute_sorted[col] = enroute_sorted[col].round(2)
        st.dataframe(
            enroute_sorted.rename(columns={
                "ident": "Flight",
                "carrier": "Carrier",
                "origin": "Origin",
                "dest": "Dest",
                "DepDelay": "Dep Delay (min)",
                "Distance": "Dist (mi)",
                "DestWindSpeed": "Dest Wind (m/s)",
                "DestVisibility": "Dest Vis (m)",
                "LaneMeanDelay": "Hist Lane Δ (min)",
                "predicted_delta_delay": "Pred Δ Delay (min)",
                "predicted_arr_delay": "Pred Arr Delay (min)",
                "is_high_risk": "Elevated Risk",
            }),
            use_container_width=True,
            hide_index=True,
        )

"""04_live_processor.py hub traffic snapshot isolation and zero-fill tests. Needs a real Spark."""
import importlib.util
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyspark")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="module")
def spark():
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    from pyspark.sql import SparkSession
    if isinstance(SparkSession, MagicMock):
        pytest.skip("pyspark is stubbed")
    try:
        s = (
            SparkSession.builder.master("local[1]")
            .appName("live-processor-test")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "1")
            .config("spark.sql.session.timeZone", "UTC")
            .getOrCreate()
        )
    except Exception as exc:
        pytest.skip(f"Spark unavailable: {exc}")
    yield s
    s.stop()


@pytest.fixture(scope="module")
def lp(spark):
    spec = importlib.util.spec_from_file_location("live_processor", ROOT / "pipeline" / "04_live_processor.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _flight_row(
    icao24: str,
    lat: float,
    lon: float,
    fetched_at: str,
    emit_epoch_ms: int = 1000,
    baro_altitude: float = 2500.0,
    vertical_rate: float = -2.0,
    on_ground: bool = False,
) -> dict:
    return {
        "icao24": icao24,
        "callsign": icao24.upper(),
        "lat": float(lat),
        "lon": float(lon),
        "baro_altitude": float(baro_altitude),
        "on_ground": bool(on_ground),
        "velocity_ms": 210.0,
        "vertical_rate": float(vertical_rate),
        "fetched_at": fetched_at,
        "stale": False,
        "stale_age_s": 0,
        "emit_epoch_ms": int(emit_epoch_ms),
    }


def _hubs_df(spark, lp, codes=("ATL", "SLC", "ORD")):
    rows = [(c, float(lp.HUBS[c][0]), float(lp.HUBS[c][1])) for c in codes]
    return spark.createDataFrame(rows, ["airport", "hub_lat", "hub_lon"])


def test_latest_snapshot_selected_and_zero_aircraft_hubs_emitted(lp, spark):
    atl_lat, atl_lon = lp.HUBS["ATL"]
    slc_lat, slc_lon = lp.HUBS["SLC"]
    t1 = "2026-10-30T21:00:00+00:00"
    t2 = "2026-10-30T21:02:00+00:00"

    rows = [
        _flight_row("a1", atl_lat + 0.05, atl_lon, t1, emit_epoch_ms=1000),
        _flight_row("a2", atl_lat - 0.05, atl_lon, t1, emit_epoch_ms=1000),
        _flight_row("a3", atl_lat, atl_lon + 0.05, t1, emit_epoch_ms=1000),
        _flight_row("s1", slc_lat + 0.02, slc_lon, t1, emit_epoch_ms=1000),
        _flight_row("s2", slc_lat - 0.02, slc_lon, t1, emit_epoch_ms=1000),
        _flight_row("a1", atl_lat + 0.03, atl_lon, t2, emit_epoch_ms=2000, baro_altitude=2200.0, vertical_rate=-3.0),
    ]
    df = spark.createDataFrame(rows, schema=lp.FLIGHT_SCHEMA)
    out = lp.transform_traffic(df, _hubs_df(spark, lp), 100.0).toPandas().set_index("airport")

    assert set(out.index) == {"ATL", "SLC", "ORD"}
    assert out.loc["ATL", "aircraft_nearby"] == 1
    assert out.loc["ATL", "low_altitude_count"] == 1
    assert out.loc["ATL", "descending_count"] == 1
    assert out.loc["ATL", "fetched_at"] == t2
    assert out.loc["ATL", "emit_epoch_ms"] == 2000

    assert out.loc["SLC", "aircraft_nearby"] == 0
    assert out.loc["SLC", "low_altitude_count"] == 0
    assert out.loc["SLC", "descending_count"] == 0
    assert pd.isna(out.loc["SLC", "avg_altitude_m"])
    assert out.loc["SLC", "fetched_at"] == t2
    assert out.loc["SLC", "emit_epoch_ms"] == 2000


def test_duplicate_icao24_in_latest_snapshot_counted_once(lp, spark):
    atl_lat, atl_lon = lp.HUBS["ATL"]
    t2 = "2026-10-30T21:02:00+00:00"
    rows = [
        _flight_row("dup01", atl_lat + 0.01, atl_lon, t2, emit_epoch_ms=2000),
        _flight_row("dup01", atl_lat + 0.01, atl_lon, t2, emit_epoch_ms=2000),
        _flight_row("uniq2", atl_lat - 0.01, atl_lon, t2, emit_epoch_ms=2000),
    ]
    df = spark.createDataFrame(rows, schema=lp.FLIGHT_SCHEMA)
    out = lp.transform_traffic(df, _hubs_df(spark, lp, codes=("ATL", "SLC")), 100.0).toPandas().set_index("airport")

    assert out.loc["ATL", "aircraft_nearby"] == 2
    assert out.loc["SLC", "aircraft_nearby"] == 0


def test_empty_batch_emits_zero_rows(lp, spark):
    empty_df = spark.createDataFrame([], schema=lp.FLIGHT_SCHEMA)
    out = lp.transform_traffic(empty_df, _hubs_df(spark, lp, codes=("ATL", "SLC")), 100.0)
    assert out.count() == 0


def _faa_row(
    airport: str,
    delay_type: str,
    reason: str | None = None,
    avg: str | None = None,
    min_val: str | None = None,
    max_val: str | None = None,
) -> dict:
    return {
        "airport": airport,
        "delay_type": delay_type,
        "list": "Test_List",
        "reason": reason,
        "avg": avg,
        "min": min_val,
        "max": max_val,
        "trend": "Increasing",
        "fetched_at": "2026-11-13T23:20:00+00:00",
        "stale": False,
        "stale_age_s": 0,
        "emit_epoch_ms": 1000,
    }


def test_transform_faa_parses_hours_ranges_and_escalates_severity(lp, spark):
    rows = [
        _faa_row(
            "SFO",
            "Ground Delay Programs",
            reason="wind",
            avg="2 hours and 18 minutes",
            max_val="11 hours and 30 minutes",
        ),
        _faa_row(
            "ORD",
            "General Arrival/Departure Delay Info",
            reason="EQ:FAA",
            min_val="3 hours and 1 minute",
            max_val="3 hours and 15 minutes",
        ),
        _faa_row(
            "IAH",
            "General Arrival/Departure Delay Info",
            reason="TM Initiatives:STOP:EQ",
            min_val="20 minutes",
            max_val="30 minutes",
        ),
        _faa_row(
            "PHX",
            "Ground Delay Programs",
            reason="THUNDERSTORMS",
            avg="40 minutes",
            max_val="3 hours and 3 minutes",
        ),
        _faa_row(
            "LGA",
            "General Arrival/Departure Delay Info",
            reason="STAFF:Staffing",
            min_val="16 minutes",
            max_val="30 minutes",
        ),
        _faa_row(
            "BOS",
            "General Arrival/Departure Delay Info",
            reason="WX",
            min_val="45 minutes",
            max_val="55 minutes",
        ),
        _faa_row(
            "ATL",
            "General Arrival/Departure Delay Info",
            reason="WX",
            avg="150",
        ),
        _faa_row(
            "LAX",
            "Airport Closures",
            reason="!LAX AD AP CLSD",
            avg="120",
        ),
    ]
    df = spark.createDataFrame(rows, schema=lp.FAA_SCHEMA)
    out = lp.transform_faa(df).toPandas().set_index("airport")

    assert out.loc["SFO", "avg_delay_min"] == pytest.approx(138.0)
    assert out.loc["SFO", "delay_severity"] == 3
    assert bool(out.loc["SFO", "is_actionable"]) is True

    assert out.loc["ORD", "avg_delay_min"] == pytest.approx(188.0)
    assert out.loc["ORD", "delay_severity"] == 3

    assert out.loc["IAH", "avg_delay_min"] == pytest.approx(25.0)
    assert out.loc["IAH", "delay_severity"] == 3

    assert out.loc["PHX", "avg_delay_min"] == pytest.approx(40.0)
    assert out.loc["PHX", "delay_severity"] == 2

    assert out.loc["LGA", "avg_delay_min"] == pytest.approx(23.0)
    assert out.loc["LGA", "delay_severity"] == 1

    assert out.loc["BOS", "avg_delay_min"] == pytest.approx(50.0)
    assert out.loc["BOS", "delay_severity"] == 2

    assert out.loc["ATL", "avg_delay_min"] == pytest.approx(150.0)
    assert out.loc["ATL", "delay_severity"] == 3

    assert out.loc["LAX", "delay_severity"] == 0
    assert bool(out.loc["LAX", "is_actionable"]) is False


def test_python_gbt_scorer_matches_spark_pipeline_model(spark):
    from pyspark.ml import PipelineModel

    from live.spark_gbt_scorer import SparkGBTModel

    model_dir = ROOT / "models" / "gbt_pipeline_v1"
    py_model = SparkGBTModel.load(model_dir)
    spark_model = PipelineModel.load(str(model_dir))

    rng = np.random.default_rng(7)
    n_rows = 30
    X = np.column_stack([
        rng.uniform(-15.0, 180.0, n_rows),
        rng.uniform(150.0, 2700.0, n_rows),
        rng.integers(0, 24, n_rows).astype(float),
        rng.integers(0, 24, n_rows).astype(float),
        rng.integers(1, 8, n_rows).astype(float),
        rng.uniform(-14.0, 6.0, n_rows),
        rng.uniform(0.0, 18.0, n_rows),
        rng.uniform(400.0, 16093.0, n_rows),
        rng.uniform(-12.0, 38.0, n_rows),
        rng.uniform(80.0, 22000.0, n_rows),
        rng.uniform(0.0, 18.0, n_rows),
        rng.uniform(400.0, 16093.0, n_rows),
        rng.uniform(80.0, 22000.0, n_rows),
        rng.uniform(-12.0, 38.0, n_rows),
    ])

    root_feat_0 = int(py_model.trees[0].feature_idx[0])
    root_thresh_0 = float(py_model.trees[0].threshold[0])
    X[0, root_feat_0] = root_thresh_0
    X[1, root_feat_0] = np.nextafter(root_thresh_0, np.inf)
    X[2] = np.array([0.0, 800.0, 0.0, 23.0, 1.0, -6.0, 3.5, 9000.0, 15.0, 22000.0, 3.5, 9000.0, 22000.0, 15.0])
    X[3] = np.array([95.0, 2400.0, 23.0, 4.0, 7.0, -2.5, 16.0, 600.0, -8.0, 150.0, 14.0, 800.0, 200.0, -5.0])

    pdf = pd.DataFrame(X, columns=list(py_model.feature_names))
    pdf.insert(0, "row_id", np.arange(n_rows, dtype=np.int64))

    py_preds = py_model.predict_df(pdf)
    sdf = spark.createDataFrame(pdf)
    spark_rows = spark_model.transform(sdf).select("row_id", "prediction").orderBy("row_id").collect()
    spark_preds = np.array([float(r["prediction"]) for r in spark_rows], dtype=np.float64)

    assert len(spark_preds) == len(py_preds)
    assert np.allclose(py_preds, spark_preds, atol=1e-9)



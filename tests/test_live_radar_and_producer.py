"""Pure-Python unit tests for Live Radar feed preparation, HTTP 429 handling, producer sink isolation, and dashboard helpers."""
import email.utils
import io
import json
import sys
import time
import urllib.error
from datetime import datetime, timedelta, timezone
from email.message import Message
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "live", ROOT / "dashboard"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _common  # noqa: E402
import aeroapi_predictor  # noqa: E402
import live_producer  # noqa: E402
import live_radar  # noqa: E402
import spark_gbt_scorer  # noqa: E402


MINI_HUBS = {
    "LAS": (36.0840, -115.1537, "Las Vegas"),
    "ATL": (33.6407, -84.4277, "Atlanta Hartsfield"),
}


def _http_429(url: str, retry_after: str | None = None) -> urllib.error.HTTPError:
    hdrs = Message()
    if retry_after is not None:
        hdrs["Retry-After"] = retry_after
    return urllib.error.HTTPError(url, 429, "Too Many Requests", hdrs, io.BytesIO(b"rate limited"))


def test_recorded_mode_preserves_three_day_old_faa_ground_stop():
    now_utc = datetime(2026, 10, 30, 22, 0, 0, tzinfo=timezone.utc)
    rec_ts = (now_utc - timedelta(days=3)).isoformat()
    wx_ts = (now_utc - timedelta(days=3) + timedelta(seconds=8)).isoformat()

    faa = pd.DataFrame([{
        "airport": "LAS",
        "delay_type": "Ground Stop Programs",
        "reason": "THUNDERSTORMS",
        "fetched_at": rec_ts,
        "stale": False,
    }])
    weather = pd.DataFrame([{
        "airport": "LAS",
        "visibility_m": 16093.0,
        "ceiling_m": 3000.0,
        "wind_kmh": 15.0,
        "wind_gust_kmh": None,
        "fetched_at": wx_ts,
        "stale": False,
    }])

    out = live_radar.prepare_live_feeds(
        weather=weather,
        faa=faa,
        traffic=pd.DataFrame(),
        source="Recorded live session",
        now_utc=now_utc,
    )
    assert out["is_recorded"] is True
    assert len(out["faa"]) == 1

    hubs = live_radar.build_hub_state(out, MINI_HUBS).set_index("airport")
    assert hubs.loc["LAS", "faa_severity"] == 3
    assert "Ground Stop Programs" in hubs.loc["LAS", "faa_programs"]
    assert "[stale]" not in hubs.loc["LAS", "faa_programs"]


def test_live_mode_preserves_stale_faa_alert_beyond_max_age_and_marks_stale():
    now_utc = datetime(2026, 10, 30, 22, 0, 0, tzinfo=timezone.utc)
    old_ts = (now_utc - timedelta(seconds=900)).isoformat()
    fresh_ts = (now_utc - timedelta(seconds=10)).isoformat()

    faa = pd.DataFrame([{
        "airport": "LAS",
        "delay_type": "Ground Stop Programs",
        "reason": "WX",
        "fetched_at": old_ts,
        "stale": True,
    }])
    weather = pd.DataFrame([{
        "airport": "LAS",
        "visibility_m": 16093.0,
        "ceiling_m": 4000.0,
        "wind_kmh": 10.0,
        "wind_gust_kmh": None,
        "fetched_at": fresh_ts,
        "stale": False,
    }])

    out = live_radar.prepare_live_feeds(
        weather=weather,
        faa=faa,
        traffic=pd.DataFrame(),
        source="Spark Gold (live)",
        now_utc=now_utc,
    )
    assert out["feed_stale"]["faa"] is True
    assert out["feed_stale"]["weather"] is False
    assert len(out["faa"]) == 1

    hubs = live_radar.build_hub_state(out, MINI_HUBS)
    by_code = hubs.set_index("airport")
    assert by_code.loc["LAS", "faa_severity"] == 3
    assert by_code.loc["LAS", "faa_programs"].endswith(" [stale]")

    label, color, subtitle = live_radar.compute_status_badge(hubs, out, now_utc=now_utc)
    assert label == "STALE"
    assert color == "#f97316"
    assert "stale feeds: faa" in subtitle


def test_live_mode_drops_unflagged_expired_faa_rows_and_flags_feed_stale():
    now_utc = datetime(2026, 10, 30, 22, 0, 0, tzinfo=timezone.utc)
    expired_ts = (now_utc - timedelta(seconds=900)).isoformat()

    faa = pd.DataFrame([{
        "airport": "LAS",
        "delay_type": "Ground Stop Programs",
        "reason": "WX",
        "fetched_at": expired_ts,
        "stale": False,
    }])
    out = live_radar.prepare_live_feeds(
        weather=pd.DataFrame(),
        faa=faa,
        traffic=pd.DataFrame(),
        source="Spark Gold (live)",
        now_utc=now_utc,
    )
    assert out["faa"].empty
    assert out["feed_stale"]["faa"] is True


def test_recording_fallback_prefers_live_recordings_then_sample_dir(tmp_path):
    rec_dir = tmp_path / "live_recordings"
    sample_dir = tmp_path / "sample"
    sample_dir.mkdir()
    sample_file = sample_dir / "live_session_20261030T213140Z.jsonl"
    sample_file.write_text(
        json.dumps({"topic": "airport_status", "value": {"airport": "LAS", "delay_type": "Ground Stop Programs"}})
        + "\n",
        encoding="utf-8",
    )

    buckets, label = live_radar._read_latest_recording(record_dir=rec_dir, sample_dir=sample_dir)
    assert label == "Sample recorded session"
    assert list(buckets["airport_status"]["airport"]) == ["LAS"]

    badge_label, badge_color, _ = live_radar.compute_status_badge(pd.DataFrame(), {"source": label})
    assert badge_label == "SAMPLE"
    assert badge_color == "#6366f1"

    rec_dir.mkdir()
    rec_file = rec_dir / "live_session_20261030T220000Z.jsonl"
    rec_file.write_text(
        json.dumps({"topic": "airport_status", "value": {"airport": "ATL", "delay_type": "Ground Delay Programs"}})
        + "\n",
        encoding="utf-8",
    )
    buckets2, label2 = live_radar._read_latest_recording(record_dir=rec_dir, sample_dir=sample_dir)
    assert label2 == "Recorded live session"
    assert list(buckets2["airport_status"]["airport"]) == ["ATL"]


def test_parse_retry_after_numeric_http_date_and_bounds():
    assert _common.parse_retry_after("120") == pytest.approx(120.0)
    assert _common.parse_retry_after("0") == pytest.approx(1.0)
    assert _common.parse_retry_after("-10") == pytest.approx(1.0)
    assert _common.parse_retry_after(None, default_s=75.0) == pytest.approx(75.0)
    assert _common.parse_retry_after("not-a-date", default_s=45.0) == pytest.approx(45.0)

    future_dt = datetime.now(timezone.utc) + timedelta(seconds=90)
    http_date = email.utils.format_datetime(future_dt, usegmt=True)
    parsed = _common.parse_retry_after(http_date)
    assert 80.0 <= parsed <= 95.0


def test_http_get_raises_rate_limit_error_immediately_on_long_429():
    url = "https://opensky-network.org/api/states/all"
    err = _http_429(url, retry_after="180")
    with patch("urllib.request.urlopen", side_effect=err) as m_open, patch("time.sleep") as m_sleep:
        with pytest.raises(_common.RateLimitError) as exc_info:
            _common.http_get(url, retries=2)
    assert exc_info.value.retry_after_s == pytest.approx(180.0)
    assert exc_info.value.url == url
    assert m_open.call_count == 1
    m_sleep.assert_not_called()


def test_http_get_retries_short_429_then_succeeds():
    url = "https://api.weather.gov/stations/KATL/observations/latest"

    class _OkResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"ok": true}'

    with patch("urllib.request.urlopen", side_effect=[_http_429(url, retry_after="4"), _OkResp()]) as m_open, patch(
        "time.sleep"
    ) as m_sleep:
        body = _common.http_get(url, retries=2)
    assert body == b'{"ok": true}'
    assert m_open.call_count == 2
    m_sleep.assert_called_once_with(4.0)


def test_source_poll_once_isolates_sink_failure_on_normal_and_failed_fetch():
    class _BrokenSink:
        def send(self, topic, rows, key_field):
            raise RuntimeError("Kafka broker down")

    src_ok = live_producer.Source(
        "faa",
        "airport_status",
        60,
        lambda: [{"airport": "ATL", "delay_type": "Ground Stop Programs"}],
        "airport",
    )
    src_ok.poll_once(_BrokenSink())
    assert src_ok.failures == 0
    assert src_ok.sink_failures == 1
    assert src_ok.sent == 0
    assert len(src_ok.last_rows) == 1

    def _fail_fetch():
        raise RuntimeError("FAA endpoint timeout")

    src_fail = live_producer.Source("faa", "airport_status", 60, _fail_fetch, "airport", republish_stale=True)
    src_fail.last_rows = [{"airport": "ATL", "delay_type": "Ground Stop Programs"}]
    src_fail.last_ok_epoch = time.time() - 65
    src_fail.poll_once(_BrokenSink())
    assert src_fail.failures == 1
    assert src_fail.sink_failures == 1
    assert src_fail.sent == 0


def test_source_poll_once_sets_cooldown_on_rate_limit_error():
    class _MemorySink:
        def __init__(self):
            self.batches = []

        def send(self, topic, rows, key_field):
            self.batches.append((topic, rows, key_field))

    def _rate_limited():
        raise _common.RateLimitError("HTTP 429", retry_after_s=180.0, url="https://opensky-network.org/api/states/all")

    src = live_producer.Source("opensky", "live_flights", 120, _rate_limited, "icao24", republish_stale=False)
    sink = _MemorySink()
    before = time.monotonic()
    src.poll_once(sink)
    assert src.failures == 1
    assert src.sink_failures == 0
    assert src.cooldown_until >= before + 179.0
    assert sink.batches == []


def test_risk_threshold_labels_and_summary_csv_benchmark_aggregation(dash):
    assert dash.format_risk_metric_label(30.0) == "Elevated risk (Δ≥30m)"
    assert dash.format_risk_metric_label(5.0) == "Elevated risk (Δ≥5m)"
    assert dash.format_risk_chart_title(30.0) == "Elevated-Risk Arrivals (Δ ≥ 30 min)"
    assert dash.get_high_risk_threshold({"streaming": {"high_risk_threshold_min": 30.0}}) == pytest.approx(30.0)

    summary_df = pd.DataFrame([{
        "config": "c4_sp8_r5000_mo20000",
        "throughput_rps": 4448.0,
        "duration_ms": 3481.0,
        "p95_batch_ms": 3923.0,
        "p50_latency_ms": float("nan"),
        "p95_latency_ms": 8967.0,
    }])
    agg = dash.aggregate_benchmark(summary_df)
    assert agg.loc[0, "p95_batch_ms"] == pytest.approx(3923.0)
    assert agg.loc[0, "p50_batch_ms"] == pytest.approx(3481.0)


def test_bundled_sample_recording_loads_with_active_faa_programs(dash, tmp_path):
    if not list(live_radar.SAMPLE_DIR.glob("live_session_*.jsonl")):
        pytest.skip("No sample recording bundled in data/sample")
    rec, label = live_radar._read_latest_recording(record_dir=tmp_path / "no_live_recordings")
    assert label == "Sample recorded session"

    flights = live_radar._latest_snapshot(rec.get("live_flights", pd.DataFrame()))
    traffic = live_radar._traffic_from_flights(flights, dash.HUB_COORDS)
    future_now = datetime(2027, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
    prepared = live_radar.prepare_live_feeds(
        weather=rec.get("weather", pd.DataFrame()),
        faa=rec.get("airport_status", pd.DataFrame()),
        traffic=traffic,
        source=label,
        now_utc=future_now,
    )
    hubs = live_radar.build_hub_state(prepared, dash.HUB_COORDS).set_index("airport")
    assert hubs.loc["LAS", "faa_severity"] == 3
    assert hubs.loc["PHX", "faa_severity"] == 2


def test_canonical_benchmark_summary_and_config_forwarding(dash, tmp_path):
    loaded = dash.read_benchmark_results()
    agg = dash.aggregate_benchmark(loaded)
    assert len(agg) == 12
    assert agg["avg_throughput"].max() == pytest.approx(4448.0, abs=1.0)  # local jsonl runs differ from the CSV by 0.3

    from benchmark import run_benchmark as rb

    with patch.object(rb.subprocess, "Popen") as mock_popen:
        rb.start_producer("localhost:9092", "flights_stream", 5000, config_path="config/pipeline_config_colab.yaml")
        prod_cmd = mock_popen.call_args[0][0]
        assert prod_cmd[-2:] == ["--config", "config/pipeline_config_colab.yaml"]

    cfg = {"kafka": {"bootstrap_servers": "localhost:9092"}, "paths": {"benchmark_results": str(tmp_path)}}
    with patch.object(rb.subprocess, "run") as mock_run:
        rb.run_streaming_job(cfg, 4, 8, 20000, "c4_sp8_r5000_mo20000", config_path="config/pipeline_config_colab.yaml")
        stream_cmd = mock_run.call_args[0][0]
        assert stream_cmd[-2:] == ["--config", "config/pipeline_config_colab.yaml"]


def test_build_fleet_map_figure_locks_usa_scope_and_vectorizes_routes(dash):
    hubs = list(dash.HUB_COORDS.keys())
    rows = []
    for i in range(500):
        origin = hubs[i % len(hubs)]
        dest = hubs[(i * 7 + 1) % len(hubs)]
        if origin == dest:
            dest = hubs[(i + 2) % len(hubs)]
        bucket = (i % len(hubs)) % 3
        delta = -3.0 if bucket == 0 else (10.0 if bucket == 1 else 42.0)
        rows.append({
            "flight_id": f"FL_{i:04d}",
            "origin": origin,
            "dest": dest,
            "dep_delay": float(i % 25),
            "predicted_delta_delay": delta,
            "is_high_risk": delta > 30.0,
        })
    flights_df = pd.DataFrame(rows)
    fig = dash.build_fleet_map_figure(flights_df, dash.HUB_COORDS, 30.0)

    assert fig.layout.dragmode is False
    assert fig.layout.geo.scope == "usa"
    assert fig.layout.geo.projection.type == "albers usa"
    assert fig.layout.geo.showsubunits is True
    assert len(fig.data) <= 5
    assert len(fig.data) == 4




def test_fresh_recording_counts_as_live_but_old_one_stays_recorded():
    now = datetime(2026, 11, 5, 21, 0, tzinfo=timezone.utc)
    fresh = now - timedelta(seconds=60)
    old = now - timedelta(hours=3)
    assert live_radar._recording_source_label("Recorded live session", fresh, now) == live_radar.LIVE_FEED_LABEL
    assert live_radar._recording_source_label("Recorded live session", old, now) == "Recorded live session"
    assert live_radar._recording_source_label("Sample recorded session", fresh, now) == "Sample recorded session"
    badge, _, _ = live_radar.compute_status_badge(pd.DataFrame(), {"source": live_radar.LIVE_FEED_LABEL})
    assert badge in ("LIVE", "STALE")


def test_multi_hour_gdp_parses_minutes_and_escalates_hub_stress_under_vfr():
    now_utc = datetime(2026, 11, 13, 23, 20, 0, tzinfo=timezone.utc)
    ts = (now_utc - timedelta(seconds=15)).isoformat()
    sfo_hubs = {"SFO": (37.6213, -122.3790, "San Francisco")}

    faa = pd.DataFrame([{
        "airport": "SFO",
        "delay_type": "Ground Delay Programs",
        "reason": "wind",
        "avg": "2 hours and 18 minutes",
        "max": "11 hours and 30 minutes",
        "fetched_at": ts,
        "stale": False,
    }])
    weather = pd.DataFrame([{
        "airport": "SFO",
        "visibility_m": 16093.0,
        "ceiling_m": 4000.0,
        "wind_kmh": 18.0,
        "wind_gust_kmh": None,
        "typical_delay_min": 8.0,
        "fetched_at": ts,
        "stale": False,
    }])

    out = live_radar.prepare_live_feeds(
        weather=weather,
        faa=faa,
        traffic=pd.DataFrame(),
        source="Spark Gold (live)",
        now_utc=now_utc,
    )
    assert out["faa"].loc[0, "avg_delay_min"] == pytest.approx(138.0)
    assert out["faa"].loc[0, "delay_severity"] == 3

    hubs = live_radar.build_hub_state(out, sfo_hubs).set_index("airport")
    assert hubs.loc["SFO", "weather_severity"] == 0
    assert hubs.loc["SFO", "faa_severity"] == 3
    assert hubs.loc["SFO", "stress"] == 3
    assert hubs.loc["SFO", "stress_label"] == "Strained"
    assert hubs.loc["SFO", "color"] == "#f97316"
    assert "~138 min" in live_radar._story_line(hubs.loc["SFO"])


def test_arrival_departure_min_max_ranges_and_stop_reason_escalate_severity():
    now_utc = datetime(2026, 11, 13, 23, 20, 0, tzinfo=timezone.utc)
    ts = (now_utc - timedelta(seconds=15)).isoformat()
    hub_coords = {
        "ORD": (41.9742, -87.9073, "Chicago O'Hare"),
        "IAH": (29.9902, -95.3368, "Houston Bush"),
        "DEN": (39.8561, -104.6737, "Denver"),
    }

    faa = pd.DataFrame([
        {
            "airport": "ORD",
            "delay_type": "General Arrival/Departure Delay Info",
            "reason": "EQ:FAA",
            "min": "3 hours and 1 minute",
            "max": "3 hours and 15 minutes",
            "fetched_at": ts,
            "stale": False,
        },
        {
            "airport": "IAH",
            "delay_type": "General Arrival/Departure Delay Info",
            "reason": "TM Initiatives:STOP:EQ",
            "min": "2 hours and 31 minutes",
            "max": "2 hours and 45 minutes",
            "fetched_at": ts,
            "stale": False,
        },
        {
            "airport": "DEN",
            "delay_type": "General Arrival/Departure Delay Info",
            "reason": "TM Initiatives:STOP:EQ",
            "min": "15 minutes",
            "max": "25 minutes",
            "fetched_at": ts,
            "stale": False,
        },
    ])
    weather = pd.DataFrame([
        {
            "airport": code,
            "visibility_m": 16093.0,
            "ceiling_m": 4000.0,
            "wind_kmh": 12.0,
            "wind_gust_kmh": None,
            "fetched_at": ts,
            "stale": False,
        }
        for code in hub_coords
    ])

    out = live_radar.prepare_live_feeds(
        weather=weather,
        faa=faa,
        traffic=pd.DataFrame(),
        source="Spark Gold (live)",
        now_utc=now_utc,
    )
    enriched = out["faa"].set_index("airport")
    assert enriched.loc["ORD", "avg_delay_min"] == pytest.approx(188.0)
    assert enriched.loc["ORD", "delay_severity"] == 3
    assert enriched.loc["IAH", "avg_delay_min"] == pytest.approx(158.0)
    assert enriched.loc["IAH", "delay_severity"] == 3
    assert enriched.loc["DEN", "avg_delay_min"] == pytest.approx(20.0)
    assert enriched.loc["DEN", "delay_severity"] == 3

    hubs = live_radar.build_hub_state(out, hub_coords).set_index("airport")
    for code in ("ORD", "IAH", "DEN"):
        assert hubs.loc[code, "faa_severity"] == 3
        assert hubs.loc[code, "stress"] == 3
        assert hubs.loc[code, "color"] == "#f97316"


def test_active_faa_delay_floors_hub_stress_at_watch_under_vfr():
    now_utc = datetime(2026, 11, 13, 23, 20, 0, tzinfo=timezone.utc)
    ts = (now_utc - timedelta(seconds=15)).isoformat()
    hub_coords = {
        "BOS": (42.3656, -71.0096, "Boston Logan"),
        "SEA": (47.4502, -122.3088, "Seattle-Tacoma"),
    }

    faa = pd.DataFrame([{
        "airport": "BOS",
        "delay_type": "General Arrival/Departure Delay Info",
        "reason": "STAFF:Staffing",
        "min": "16 minutes",
        "max": "30 minutes",
        "fetched_at": ts,
        "stale": False,
    }])
    weather = pd.DataFrame([
        {
            "airport": "BOS",
            "visibility_m": 16093.0,
            "ceiling_m": 4000.0,
            "wind_kmh": 10.0,
            "wind_gust_kmh": None,
            "fetched_at": ts,
            "stale": False,
        },
        {
            "airport": "SEA",
            "visibility_m": 16093.0,
            "ceiling_m": 600.0,
            "wind_kmh": 10.0,
            "wind_gust_kmh": None,
            "fetched_at": ts,
            "stale": False,
        },
    ])

    out = live_radar.prepare_live_feeds(
        weather=weather,
        faa=faa,
        traffic=pd.DataFrame(),
        source="Spark Gold (live)",
        now_utc=now_utc,
    )
    assert out["faa"].loc[0, "avg_delay_min"] == pytest.approx(23.0)
    assert out["faa"].loc[0, "delay_severity"] == 1

    hubs = live_radar.build_hub_state(out, hub_coords).set_index("airport")
    assert hubs.loc["BOS", "weather_severity"] == 0
    assert hubs.loc["BOS", "faa_severity"] == 1
    assert hubs.loc["BOS", "stress"] == 2
    assert hubs.loc["BOS", "stress_label"] == "Watch"
    assert hubs.loc["BOS", "color"] == "#fbbf24"

    assert hubs.loc["SEA", "weather_severity"] == 1
    assert hubs.loc["SEA", "faa_severity"] == 0
    assert hubs.loc["SEA", "stress"] == 1
    assert hubs.loc["SEA", "stress_label"] == "Calm"
    assert hubs.loc["SEA", "color"] == "#10b981"


def test_plain_numeric_duration_fallback_and_closures_stay_zero_severity():
    faa = pd.DataFrame([
        {
            "airport": "ATL",
            "delay_type": "General Arrival/Departure Delay Info",
            "reason": "WX",
            "avg": "150",
            "min": None,
            "max": None,
        },
        {
            "airport": "PHX",
            "delay_type": "General Arrival/Departure Delay Info",
            "reason": "TM Initiatives:MIT:WX",
            "avg": None,
            "min": "50 minutes",
            "max": None,
        },
        {
            "airport": "LAX",
            "delay_type": "Airport Closures",
            "reason": "!LAX AD AP CLSD",
            "avg": "120",
            "min": None,
            "max": None,
        },
    ])
    enriched = live_radar._enrich_faa(faa).set_index("airport")
    assert enriched.loc["ATL", "avg_delay_min"] == pytest.approx(150.0)
    assert enriched.loc["ATL", "delay_severity"] == 3
    assert enriched.loc["PHX", "avg_delay_min"] == pytest.approx(50.0)
    assert enriched.loc["PHX", "delay_severity"] == 2
    assert enriched.loc["LAX", "delay_severity"] == 0


def test_live_producer_default_weather_interval_below_stale_threshold(capsys):
    argv = ["live_producer.py", "--dry-run", "--once", "--no-opensky", "--no-aeroapi", "--hubs", "ATL"]
    with (
        patch.object(sys, "argv", argv),
        patch.object(live_producer, "fetch_faa", return_value=([], b"<AIRPORT_STATUS_INFORMATION/>")),
        patch.object(live_producer, "fetch_hub_weather", return_value={"airport": "ATL"}),
    ):
        live_producer.main()
    captured = capsys.readouterr().out
    assert "weather(120s)" in captured


def _recursive_tree_predict(nodes_by_id: dict[int, dict], node_id: int, row: np.ndarray) -> float:
    node = nodes_by_id[node_id]
    if node["leftChild"] == -1:
        return float(node["prediction"])
    split = node["split"]
    threshold = float(split["leftCategoriesOrThreshold"][0])
    child_id = node["leftChild"] if float(row[split["featureIndex"]]) <= threshold else node["rightChild"]
    return _recursive_tree_predict(nodes_by_id, child_id, row)


def test_spark_gbt_scorer_loads_90_trees_and_matches_recursive_traversal():
    model_dir = ROOT / "models" / "gbt_pipeline_v1"
    model = spark_gbt_scorer.SparkGBTModel.load(model_dir)

    assert model.num_trees == 90
    assert model.max_depth == 8
    assert list(model.feature_names) == aeroapi_predictor.FEATURE_COLS_14
    assert spark_gbt_scorer.load_gbt_model(model_dir) is spark_gbt_scorer.load_gbt_model(model_dir)

    gbt_stage = next(p for p in (model_dir / "stages").iterdir() if p.is_dir() and "GBT" in p.name)
    weights = {
        int(r["treeID"]): float(r["weights"])
        for r in pq.read_table(gbt_stage / "treesMetadata").to_pylist()
    }
    raw_trees: dict[int, dict[int, dict]] = {}
    for row in pq.read_table(gbt_stage / "data").to_pylist():
        nd = row["nodeData"]
        raw_trees.setdefault(int(row["treeID"]), {})[int(nd["id"])] = nd

    root_feat = int(raw_trees[0][0]["split"]["featureIndex"])
    root_thresh = float(raw_trees[0][0]["split"]["leftCategoriesOrThreshold"][0])

    rng = np.random.default_rng(2026)
    X = np.column_stack([
        rng.uniform(-15.0, 140.0, 20),
        rng.uniform(150.0, 2650.0, 20),
        rng.integers(0, 24, 20).astype(float),
        rng.integers(0, 24, 20).astype(float),
        rng.integers(1, 8, 20).astype(float),
        rng.uniform(-14.0, 4.0, 20),
        rng.uniform(0.0, 18.0, 20),
        rng.uniform(400.0, 16093.0, 20),
        rng.uniform(-12.0, 38.0, 20),
        rng.uniform(80.0, 22000.0, 20),
        rng.uniform(0.0, 18.0, 20),
        rng.uniform(400.0, 16093.0, 20),
        rng.uniform(80.0, 22000.0, 20),
        rng.uniform(-12.0, 38.0, 20),
    ])
    X[0, root_feat] = root_thresh
    X[1, root_feat] = np.nextafter(root_thresh, np.inf)

    manual_preds = np.array([
        sum(weights[tid] * _recursive_tree_predict(raw_trees[tid], 0, row) for tid in range(len(weights)))
        for row in X
    ])

    array_preds = model.predict_array(X)
    df_preds = model.predict_df(pd.DataFrame(X, columns=list(model.feature_names)))

    assert np.all(np.isfinite(array_preds))
    assert np.allclose(array_preds, manual_preds, atol=1e-12, rtol=0.0)
    assert np.allclose(df_preds, manual_preds, atol=1e-12, rtol=0.0)
    assert len(model.predict_array(np.empty((0, 14)))) == 0

    with pytest.raises(ValueError):
        model.predict_array(np.zeros((2, 13)))
    with pytest.raises(ValueError):
        model.predict_df(pd.DataFrame({"DepDelay": [0.0]}))


def test_aeroapi_predictor_uses_directional_lane_mean_and_real_spark_gbt():
    lane_table = pq.read_table(ROOT / "models" / "lane_mean.parquet", columns=["Origin", "Dest", "LaneMeanDelay"])
    lane_map = {
        (str(o).upper(), str(d).upper()): float(v)
        for o, d, v in zip(
            lane_table.column("Origin").to_pylist(),
            lane_table.column("Dest").to_pylist(),
            lane_table.column("LaneMeanDelay").to_pylist(),
        )
    }
    pair_ab = ("ATL", "JFK")
    pair_ba = ("JFK", "ATL")
    assert pair_ab in lane_map and pair_ba in lane_map
    assert lane_map[pair_ab] != pytest.approx(lane_map[pair_ba])

    flights = pd.DataFrame([
        {
            "flight_id": "F1",
            "origin": "ATL",
            "dest": "JFK",
            "status_category": "arrived",
            "dep_delay": 18.0,
            "actual_delta_delay": -6.0,
            "distance": 760.0,
            "wheels_off_utc": "2026-11-05T18:15:00Z",
            "crs_arr_time_utc": "2026-11-05T20:30:00Z",
        },
        {
            "flight_id": "F2",
            "origin": "JFK",
            "dest": "ATL",
            "status_category": "arrived",
            "dep_delay": 5.0,
            "actual_delta_delay": -4.0,
            "distance": 760.0,
            "wheels_off_utc": "2026-11-05T19:00:00Z",
            "crs_arr_time_utc": "2026-11-05T21:30:00Z",
        },
        {
            "flight_id": "F3",
            "origin": "ZZZ",
            "dest": "YYY",
            "status_category": "enroute",
            "dep_delay": 12.0,
            "actual_delta_delay": None,
            "distance": 900.0,
            "wheels_off_utc": "2026-11-05T20:00:00Z",
            "crs_arr_time_utc": "2026-11-05T22:15:00Z",
        },
    ])
    weather = pd.DataFrame([
        {"airport": "ATL", "wind_kmh": 14.4, "visibility_m": 16093.0, "temp_c": 18.0, "ceiling_m": 22000.0},
        {"airport": "JFK", "wind_kmh": 21.6, "visibility_m": 12000.0, "temp_c": 11.0, "ceiling_m": 3000.0},
    ])

    scored = aeroapi_predictor.enrich_and_score_live_flights(flights, weather_df=weather)
    by_id = scored.set_index("flight_id")

    assert by_id.loc["F1", "LaneMeanDelay"] == pytest.approx(lane_map[pair_ab], abs=1e-9)
    assert by_id.loc["F2", "LaneMeanDelay"] == pytest.approx(lane_map[pair_ba], abs=1e-9)
    assert by_id.loc["F1", "pred_lane_mean"] == pytest.approx(lane_map[pair_ab], abs=1e-9)
    assert np.isfinite(by_id.loc["F3", "LaneMeanDelay"])

    expected_gbt = spark_gbt_scorer.load_gbt_model().predict_df(scored)
    assert np.allclose(scored["predicted_delta_delay"].to_numpy(), expected_gbt, atol=1e-12)

    ev = aeroapi_predictor.evaluate_live_vs_historical(scored)
    assert ev["has_live"] is True
    assert list(ev["comparison_table"]["Model"]) == [
        "Baseline 1: Predict 0 (No Change)",
        "Baseline 2: Historical Route Mean",
        "Tuned Spark GBT (90 trees, depth 8)",
    ]


def test_spark_gbt_scorer_produces_finite_predictions_on_aeroapi_sample():
    sample_path = ROOT / "data" / "live_samples" / "aeroapi_flights_20261106T021838Z.json"
    if not sample_path.is_file():
        pytest.skip("Bundled AeroAPI sample not present in data/live_samples")

    flights = pd.DataFrame(json.loads(sample_path.read_text(encoding="utf-8")))
    scored = aeroapi_predictor.enrich_and_score_live_flights(flights)

    assert len(scored) == len(flights)
    for col in ("LaneMeanDelay", "predicted_delta_delay", "predicted_arr_delay"):
        vals = scored[col].to_numpy(dtype=float)
        assert np.all(np.isfinite(vals))

    ev = aeroapi_predictor.evaluate_live_vs_historical(scored)
    assert ev["has_live"] is True
    assert ev["arrived_count"] == 505
    assert ev["live_gbt_mae"] < ev["live_zero_mae"]



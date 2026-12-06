"""The committed live-vs-historical comparison must stay consistent and honestly labelled."""
import json
from pathlib import Path

import pandas as pd

MODELS = Path(__file__).resolve().parent.parent / "models"


def test_live_vs_historical_table_is_consistent():
    t = pd.read_csv(MODELS / "live_vs_historical.csv")
    assert len(t) == 3
    no_change, route_mean, estimator = t.iloc[0], t.iloc[1], t.iloc[2]
    assert route_mean["live_mae"] < no_change["live_mae"]
    assert estimator["live_mae"] < no_change["live_mae"]
    assert route_mean["hist_mae"] < no_change["hist_mae"]
    assert estimator["hist_mae"] < route_mean["hist_mae"]
    assert "Spark GBT" in estimator["model"]
    assert "Route Mean" in route_mean["model"]


def test_live_vs_historical_summary_states_its_caveats():
    s = json.loads((MODELS / "live_vs_historical.json").read_text(encoding="utf-8"))
    assert s["landed_flights_scored"] > 0
    assert s["hist_validation_flights"] == 3041312
    text = " ".join(s["caveats"]).lower()
    assert "models/gbt_pipeline_v1" in text
    assert "models/lane_mean.parquet" in text
    assert "one calm evening" in text


# Evaluation reference: HyperLogistics-Stream

> COMP-SCI 5540 (UMKC, Fall 2026). Every metric in this document traces to committed outputs in `models/` (`training_metrics.json`, `ablation.csv`, `tuning_results.csv`, `takeoff_weather_ablation.csv`, `temporal_stability_2024.csv`, `weather_regime_insights.csv`, `wind_tier_insights.csv`, `weekday_insights_2024.csv`, `hub_summary_40.csv`, `corridor_asymmetry.csv`, `monthly_insights_2024.csv`, `error_by_*.csv`, `live_vs_historical.*`, `real_flight_walkthrough_2024.json`, and `nov13_outage_summary.json`), the streaming benchmark in `benchmark/results/benchmark_summary.csv`, and the `pytest` suite in `tests/`.

## 1. Scope and evaluation setup

Evaluation mirrors the Five Study Objectives in the Final Report across one Core Pillar (Objectives 1 to 3) and two extension layers (Objectives 4 and 5).

| Objective | Question evaluated | Committed evidence | Section |
|---|---|---|---|
| Objective 1 (Core Pillar) | How do schedule padding and directional corridor asymmetry vary across all 40 U.S. hubs? | `models/hub_summary_40.csv`, `models/corridor_asymmetry.csv` | 3.4 |
| Objective 2 (Core Pillar) | How do delays compound by hour, weekday, month, and across halves of 2024? | `models/weekday_insights_2024.csv`, `models/monthly_insights_2024.csv`, `models/temporal_stability_2024.csv`, `models/error_by_hour.csv` | 2.3, 3.4 |
| Objective 3 (Core Pillar) | Which destination weather regimes drive total volume, per-flight risk rate, and per-flight severity? | `models/weather_regime_insights.csv`, `models/wind_tier_insights.csv` | 3.3 |
| Objective 4 (Extension Layer 1) | Does a takeoff-time 14-feature GBT beat baselines without look-ahead or overfitting? | `models/training_metrics.json`, `models/ablation.csv`, `models/tuning_results.csv`, `models/takeoff_weather_ablation.csv`, `models/error_by_*.csv` | 2, 3.1, 3.2, 3.4 |
| Objective 5 (Extension Layer 2) | How does Kafka-to-Spark streaming scale, and how did live alerts behave during the Nov 13, 2026 FAA grounding? | `benchmark/results/benchmark_summary.csv`, `models/live_vs_historical.*`, `models/nov13_outage_summary.json`, `tests/` | 4, 5, 7 |
| Limitations | What can this study not claim? | Mapped explicitly to Objectives 1 to 5 | 6 |

### Definitions and protocol

- **Target variable.** `delta_delay = ArrDelay - DepDelay` in minutes. Negative values mean airborne time recovered. Positive values mean airborne delay added. Commercial domestic flights act as a public proxy for middle-mile freight across the 40 U.S. hubs in `config/hubs.py` (including five express air-cargo hubs: `CVG`, `MEM`, `SDF`, `IND`, and `ONT`).
- **Chronological split and validation role.** Models train on `2018`, `2019`, `2021`, `2022`, and `2023` (`14,384,130` completed hub-to-hub flights across `40` hubs; `2020` is excluded because pandemic schedules distorted traffic). Year `2024` (`3,041,312` flights across `1,388` corridors) serves as the `2024` chronological validation set. All training rows and `lane_mean.parquet` priors predate `2024`, and `scripts/tune_gbt.py` used `2024` to pick the depth-8 champion across five coarse capacity trials. Section 2.3 checks stability across all four quarters and both halves of `2024`.
- **Uniform scoring yardstick.** Every baseline and model tier is scored on the exact same `3,041,312` flights from `2024`. Weather-regime and wind-tier tables cover the `3,034,193` flights (`99.8%`) with matched destination NOAA ISD observations.
- **Metrics.** MAE is mean absolute arrival-time error in minutes (lower is better). RMSE penalizes large tail errors more heavily. Gain versus no-change measures percentage MAE reduction relative to assuming `delta_delay = 0`.
- **Severe-tail threshold convention.** `models/error_by_bucket.csv` (`pipeline/04_error_analysis.py`) uses lower-edge-inclusive intervals (`delta_delay >= 15.0`), giving `211,439` flights (`7.0%` or `6.95%`). All v3 analytics tables (`hub_summary_40.csv`, `weekday_insights_2024.csv`, `temporal_stability_2024.csv`, `weather_regime_insights.csv`, and `wind_tier_insights.csv`) use strictly `delta_delay > 15.0`, giving `6.4%` (`6.39%` across all `3,041,312` flights and `194,060` flights or `6.40%` across `3,034,193` weather-matched flights).

## 2. Model accuracy, serving paths, and 2024 stability

### 2.1 Model comparison across 40 U.S. hubs

Training spans `2018` to `2023` excluding `2020` (`14,384,130` flights). Validation spans Jan to Dec `2024` (`3,041,312` flights). Errors are in minutes (lower is better).

| Model tier | Features | Train MAE | Val MAE | Val RMSE | Gain vs. no-change |
|---|---:|---:|---:|---:|---:|
| Baseline 1: No-Change (`delta = 0`) | 0 | 11.846 | 12.042 | 15.801 | 0.0% |
| Baseline 2: Historical Route Mean (`1,388` lanes) | 1 | 9.905 | 10.193 | 14.614 | 15.4% better |
| Random Forest, full weather (`100` trees, depth `5`) | 14 | 9.800 | 10.079 | 14.459 | 16.3% better |
| GBT without weather (`50` trees, depth `5`) | 6 | 9.783 | 10.053 | 14.330 | 16.5% better |
| Default GBT, full weather (`50` trees, depth `5`) | 14 | 9.671 | 9.940 | 14.155 | 17.5% better |
| Tuned GBT, takeoff-time dest weather (`90` trees, depth `8`)* | 14 | n/a* | 9.799 | 13.859 | 18.6% better |
| **Tuned GBT champion, arrival-time dest weather (`iter4`, `90` trees, depth `8`)** | 14 | **9.469** | **9.774** | **13.822** | **18.8% better** |

*The takeoff-weather row re-scores `2024` using the arrival-trained 90-tree GBT (`Train MAE 9.469` min) with takeoff-hour destination weather. It does not retrain a separate tree ensemble on takeoff weather, and no bootstrap confidence intervals were computed.

Key accuracy observations from the table above:

- Directional corridor priors (`lane_mean.parquet`) remove most of the baseline error, cutting MAE from `12.042` to `10.193` min (`1.85` of the `2.27` total minutes gained by the tuned GBT).
- Regularized depth-8 capacity (`maxDepth=8`, `maxIter=90`, `stepSize=0.07`, `maxBins=128`, `minInstancesPerNode=500`, `subsamplingRate=0.8`) drops `2024` MAE from `9.940` to `9.774` min, beating the lane-mean baseline by `0.420` min (`4.12%`) and Random Forest by `0.305` min.
- Overfitting stays bounded. The historical lane mean already shifts by `+0.288` min between training (`9.905`) and `2024` (`10.193`). The tuned GBT's train-to-validation gap is `+0.304` min, leaving `+0.016` min of excess gap.
- Tuned GBT beats both baselines at all `40` hubs. All five express cargo hubs (`CVG` `9.460`, `MEM` `9.163`, `SDF` `9.096`, `IND` `8.947`, and `ONT` `8.045` min) sit below the `9.774`-min network mean, partially supporting the freight proxy.

### 2.2 Three serving paths and model boundaries

| Path or baseline | Mechanism | Runtime module | Role and verification |
|---|---|---|---|
| Baseline 1 (no change) | Predicts `delta_delay = 0` | Any | Reference floor for static departure-delay boards |
| Baseline 2 (lane mean) | Training-only directional `Origin -> Dest` mean (`1,388` lanes) | `models/lane_mean.parquet` | Captures static corridor schedule padding |
| Random Forest baseline | `100`-tree depth-5 `RandomForestRegressor` (`14` features) | `models/rf_pipeline_v1` | Bagging comparison (`10.079` min val MAE) |
| Path 1: Historical replay | Spark MLlib `GBTRegressor` (`90` trees, depth `8`) | `pipeline/03_stream_processor.py` | Broadcast-joins NOAA weather and `lane_mean.parquet`, scores Kafka replay, writes deduplicated Gold Parquet |
| Path 2: Live Hub Radar | NWS METAR tier, FAA delay severity parser, OpenSky `100 km` count, and `baseline_hub_hour_dow.parquet` join | `pipeline/04_live_processor.py` | Computes `0` to `6` hub stress across 40 hubs without invoking GBT |
| Path 3: Live Flight ETA | Pure-Python NumPy `SparkGBTModel` loading `models/gbt_pipeline_v1` and `models/lane_mean.parquet` | `live/spark_gbt_scorer.py`, `live/aeroapi_predictor.py` | Scores all new AeroAPI captures without a JVM. Matches PySpark within `1e-9` (`tests/test_live_processor_spark.py`) and matches Spark `2024` MAE and bias to `0.000` min across all `40` hubs with Spark's `0.0` unseen-lane fill (`scripts/compute_v3_tables.py`) |

### 2.3 Temporal stability across 2024 quarters and halves

Because `scripts/tune_gbt.py` selected depth `8` on `2024`, `models/temporal_stability_2024.csv` verifies whether gains hold across every quarter and both halves of `2024` (using Spark's `0.0` unseen-lane fill and strictly `delta_delay > 15` min).

| Period | Flights | Mean ArrDelay | Mean Delta | Late >15m | No-Change MAE | Lane-Mean MAE | GBT Takeoff Wx MAE | GBT Arrival Wx MAE | Arrival Gain | Takeoff Gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 (Jan to Mar) | 702,051 | +5.88 | -6.39 | 6.52% | 12.686 | 10.778 | 10.203 | 10.185 | 19.72% | 19.57% |
| Q2 (Apr to Jun) | 781,551 | +11.76 | -4.91 | 7.02% | 11.758 | 10.203 | 9.892 | 9.870 | 16.06% | 15.87% |
| Q3 (Jul to Sep) | 786,106 | +11.37 | -5.08 | 6.86% | 11.738 | 10.000 | 9.701 | 9.661 | 17.70% | 17.35% |
| Q4 (Oct to Dec) | 771,604 | +1.42 | -6.99 | 5.17% | 12.055 | 9.848 | 9.438 | 9.417 | 21.88% | 21.71% |
| **H1 (Jan to Jun)** | **1,483,602** | **+8.98** | **-5.61** | **6.78%** | **12.197** | **10.475** | **10.039** | **10.019** | **17.86%** | **17.69%** |
| **H2 (Jul to Dec)** | **1,557,710** | **+6.44** | **-6.02** | **6.02%** | **11.895** | **9.925** | **9.571** | **9.540** | **19.80%** | **19.54%** |
| **Full 2024** | **3,041,312** | **+7.68** | **-5.82** | **6.39%** | **12.042** | **10.193** | **9.799** | **9.774** | **18.84%** | **18.63%** |

The tuned GBT beats both baselines in every quarter and improves from H1 (`17.86%` gain) to H2 (`19.80%` gain), showing no late-year decay. Takeoff-hour weather tracks arrival-hour weather within `0.02` to `0.04` min in every period.

## 3. Weather ablation, tuning, weather regimes, and 40-hub error analysis

### 3.1 Weather ablation and controlled 5-stage GBT tuning

**Fixed depth-5 weather ablation (`models/ablation.csv`, 40 hubs):**

| Model step | Added features | Val MAE | Val RMSE | Gain vs. no weather |
|---|---|---:|---:|---:|
| `gbt_no_weather` | None (6 lane and schedule features) | 10.053 | 14.330 | 0.00% |
| `gbt_dest_wind_vis_temp` | + destination wind, visibility, temperature | 10.017 | 14.278 | 0.36% |
| `gbt_dest_plus_ceiling` | + destination ceiling | 10.005 | 14.259 | 0.48% |
| `gbt_full_weather` | + origin wind, visibility, ceiling, temperature | **9.940** | **14.155** | **1.12%** |

**Controlled 5-stage GBT tuning (`scripts/tune_gbt.py`, `models/tuning_results.csv`):**

| Stage | Parameters (`depth / trees / lr / bins / minLeaf / subsample`) | Train MAE | Val MAE | Val RMSE | Excess gap | Outcome |
|---|---|---:|---:|---:|---:|---|
| `iter0_baseline_default` | `5 / 50 / 0.10 / 32 / 1 / 1.0` | 9.671 | 9.940 | 14.155 | -0.018 | Baseline |
| `iter1_fine_bins_128` | `5 / 50 / 0.10 / 128 / 100 / 1.0` | 9.673 | 9.950 | 14.170 | -0.011 | Rejected (RMSE regression) |
| `iter2_depth6_leaf200` | `6 / 65 / 0.10 / 128 / 200 / 1.0` | 9.586 | 9.869 | 14.019 | -0.005 | Accepted (`-0.071` min) |
| `iter3_depth7_stochastic` | `7 / 85 / 0.08 / 128 / 300 / 0.8` | 9.514 | 9.809 | 13.895 | +0.007 | Accepted (`-0.131` min) |
| **`iter4_depth8_capacity_probe`** | **`8 / 90 / 0.07 / 128 / 500 / 0.8`** | **9.469** | **9.774** | **13.822** | **+0.016** | **Champion (`-0.167` min)** |
| `iter5_adaptive_refinement` | `8 / 115 / 0.055 / 128 / 600 / 0.8` | 9.473 | 9.776 | 13.829 | +0.015 | Rejected (plateau `+0.003` min) |

Adding all eight surface weather features lowers depth-5 average MAE by `0.112` min (`1.12%`). Regularized depth-8 capacity removes an additional `0.167` min (`9.940` down to `9.774` min). On the champion GBT, split importances assign `0.200` to the eight weather columns and `0.426` to schedule time and weekday columns, compared to `0.054` for pre-aggregated `LaneMeanDelay`. Because continuous features generate more candidate splits, the ablation table above is the reliable measure of average weather lift.

### 3.2 Zero-look-ahead takeoff-time destination weather check

Historical training joins observed destination NOAA weather at `sched_arr_hour_utc` (1 to 6 hours after takeoff), which represents an oracle upper bound over archived TAF forecasts. To test zero look-ahead at pushback, `scripts/compute_final_insights.py` and `scripts/compute_v3_tables.py` re-score the frozen 90-tree champion GBT across all `3,041,312` flights in `2024` using destination NOAA weather observed strictly at `wheels_off_hour_utc` (`models/takeoff_weather_ablation.csv`).

| Condition (`3,041,312` flights in 2024) | Val MAE (min) | Val RMSE (min) | Gain vs. no-change |
|---|---:|---:|---:|
| Baseline 1: No-Change (`delta = 0`) | 12.0424 | 15.8007 | 0.00% |
| Baseline 2: Historical Route Mean | 10.1923 | 14.6128 | 15.36% |
| **Tuned GBT (Takeoff-Time Dest Weather)** | **9.7986** | **13.8592** | **18.63%** |
| Tuned GBT (Arrival-Time Dest Weather) | 9.7730 | 13.8218 | 18.84% |

- **Unseen-lane fill note.** `takeoff_weather_ablation.csv` fills `1,125` unseen `2024` lane rows with the global training mean (`9.7730` arrival and `9.7986` takeoff). Matching Spark's `0.0` unseen-lane fill in `temporal_stability_2024.csv` gives `9.7735` arrival and `9.7992` takeoff, matching PySpark's `9.7735` to `0.000` min across all `40` hubs.
- **Gain retention.** Replacing arrival-hour destination weather with takeoff-hour destination weather costs `0.026` min MAE (`0.037` min RMSE), retaining `98.9%` of the total gain over no-change (`2.244 / 2.269` min). Under `LIFR` fog, takeoff-time weather (`11.619` min MAE) slightly beats arrival-time weather (`11.666` min) because fog banks and Ground Delay Programs often begin prior to takeoff.
- **Re-scoring scope.** This test re-scores the arrival-trained 90-tree GBT rather than retraining a separate ensemble on takeoff-hour weather.

### 3.3 Three-way weather-regime and wind-tier synthesis

Stratifying all `3,034,193` weather-matched `2024` flights (`99.8%` NOAA destination match rate) separates **total volume**, **per-flight risk rate**, and **per-flight severity**. Severe airborne loss is strictly `delta_delay > 15` min (`194,060` flights).

**By FAA destination ceiling and visibility category (`models/weather_regime_insights.csv`):**

| Flight category | Flights | Share | Mean Dep | Mean Arr | Mean Delta | Early >5m | Late >15m | P90 Delta | NC MAE | GBT Takeoff MAE | GBT Arrival MAE | Net Arr Delay Share | Pos Arr Delay Share | Severe Loss >15m (n) | Severe Loss Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| VFR | 2,682,393 | 88.41% | +13.37 | +7.20 | -6.18 | 58.23% | 5.94% | +10.0 | 11.998 | 9.639 | 9.610 | 82.68% | 86.37% | 159,267 | 82.07% |
| MVFR | 208,705 | 6.88% | +13.31 | +9.36 | -3.95 | 51.29% | 8.51% | +14.0 | 11.997 | 10.515 | 10.501 | 8.37% | 7.33% | 17,763 | 9.15% |
| IFR | 86,917 | 2.86% | +16.99 | +15.48 | -1.51 | 46.46% | 12.29% | +19.0 | 12.920 | 11.779 | 11.752 | 5.76% | 3.95% | 10,679 | 5.50% |
| LIFR | 56,178 | 1.85% | +15.45 | +13.27 | -2.17 | 47.89% | 11.31% | +17.0 | 12.781 | 11.619 | 11.666 | 3.19% | 2.34% | 6,351 | 3.27% |

**By destination surface wind-speed tier (`models/wind_tier_insights.csv`):**

| Wind tier | Flights | Share | Mean Dep | Mean Arr | Mean Delta | Early >5m | Late >15m | P90 Delta | Net Arr Delay Share | Pos Arr Delay Share | Severe Loss >15m (n) | Severe Loss Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `<5 m/s` Calm | 2,134,774 | 70.36% | +13.07 | +6.87 | -6.20 | 58.20% | 5.86% | +10.0 | 62.81% | 67.48% | 125,019 | 64.42% |
| `5-10 m/s` Moderate | 854,230 | 28.15% | +14.22 | +9.17 | -5.06 | 55.23% | 7.46% | +12.0 | 33.53% | 30.15% | 63,753 | 32.85% |
| `10-15 m/s` Strong | 44,470 | 1.47% | +20.79 | +18.37 | -2.42 | 49.21% | 11.48% | +18.0 | 3.50% | 2.28% | 5,105 | 2.63% |
| `>=15 m/s` Gale | 719 | 0.02% | +45.02 | +51.11 | +6.09 | 33.52% | 25.45% | +31.0 | 0.16% | 0.08% | 183 | 0.09% |

Three-way operational synthesis:

1. **Total volume.** Clear `VFR` accounts for `88.41%` of flights, so it carries `86.37%` of all positive arrival-delay minutes and `82.07%` (`159,267`) of all severe airborne losses. Non-VFR regimes (`MVFR`, `IFR`, and `LIFR`) cover `11.59%` of traffic (`351,800` flights) yet generate a disproportionate `17.93%` (`34,793`) of severe losses, `17.32%` of net arrival delay, and `13.63%` of positive arrival-delay minutes (`7.33 + 3.95 + 2.34 = 13.62%` from rounded cells).
2. **Per-flight risk rate.** Dropping from `VFR` to `IFR` more than doubles average arrival delay (`+7.20` to `+15.48` min) and severe airborne loss rate (`5.94%` to `12.29%`) while erasing three-quarters of normal airborne recovery (`-6.18` to `-1.51` min). `LIFR` dips slightly below `IFR` (`+13.27` min arrival delay, `11.31%` severe loss) because BTS completed-flight logs omit cancelled and diverted flights during dense fog closures.
3. **Per-flight severity.** Gale-force winds (`>= 15 m/s`) hit only `719` flights (`0.02%` of traffic and `0.08%` of positive delay volume), yet push average arrival delay to `+51.11` min, flip mean `delta_delay` to `+6.09` min net loss, and push `25.45%` of flights past `15` minutes lost (`P90 +31.0` min).

### 3.4 Full 40-hub breakdown, delay buckets, weekdays, and walkthrough

`pipeline/04_error_analysis.py` scores `models/gbt_pipeline_v1` across all `3,041,312` flights in `2024`, yielding a flight-weighted MAE of `9.774` min (`models/training_metrics.json`). `scripts/compute_v3_tables.py` reproduces every hub's MAE, bias, and mean delta to `0.000` min in pure Python. Compare hubs by rates and errors rather than raw counts, since `ATL` (`163,095`) handles `8.8x` the commercial departures of `MEM` (`18,576`).

**Full 40-hub table (`models/hub_summary_40.csv`, `grouping_axis = Origin`, sorted by GBT MAE descending):**

| Hub | Hub name | Flights | Mean Dep | Mean Arr | Mean Delta | Early >5m | Late >15m | GBT MAE | Lane-Mean MAE | No-Change MAE | GBT Bias |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| JFK | New York JFK | 85,475 | +12.21 | +2.73 | -9.48 | 64.52% | 8.49% | 13.319 | 14.107 | 17.154 | -0.980 |
| EWR | Newark Liberty | 89,769 | +15.11 | +7.56 | -7.56 | 62.99% | 8.30% | 12.228 | 13.022 | 15.478 | -0.251 |
| BOS | Boston Logan | 110,299 | +11.87 | +3.69 | -8.19 | 62.39% | 6.67% | 11.443 | 11.962 | 14.460 | -0.003 |
| MIA | Miami | 80,044 | +20.59 | +15.33 | -5.26 | 56.65% | 8.45% | 11.333 | 11.671 | 13.143 | +0.318 |
| PHL | Philadelphia | 72,274 | +15.29 | +8.29 | -7.00 | 62.43% | 7.64% | 11.199 | 11.983 | 14.330 | +0.058 |
| IAD | Washington Dulles | 40,814 | +10.64 | +3.55 | -7.09 | 60.73% | 6.79% | 10.859 | 11.408 | 13.647 | +0.165 |
| ORD | Chicago O'Hare | 153,890 | +15.82 | +10.20 | -5.63 | 57.31% | 7.59% | 10.486 | 11.227 | 12.805 | +0.236 |
| MCO | Orlando | 110,175 | +16.28 | +11.17 | -5.11 | 57.16% | 7.27% | 10.239 | 10.615 | 12.198 | +0.180 |
| DCA | Washington Reagan | 78,046 | +11.84 | +4.70 | -7.14 | 62.24% | 6.29% | 10.227 | 10.924 | 13.260 | +0.464 |
| LAX | Los Angeles | 138,178 | +11.00 | +4.91 | -6.09 | 56.50% | 6.15% | 9.977 | 10.252 | 12.098 | -0.882 |
| SEA | Seattle-Tacoma | 100,218 | +10.02 | +5.38 | -4.64 | 50.88% | 6.79% | 9.964 | 10.225 | 11.336 | -1.166 |
| MSP | Minneapolis | 76,306 | +9.42 | +3.41 | -6.02 | 57.99% | 7.11% | 9.930 | 10.562 | 12.511 | -1.030 |
| SFO | San Francisco | 98,109 | +15.20 | +7.81 | -7.40 | 60.54% | 5.09% | 9.854 | 10.123 | 12.412 | +0.353 |
| SAN | San Diego | 69,297 | +12.92 | +9.25 | -3.67 | 49.59% | 8.01% | 9.804 | 10.141 | 11.248 | -2.075 |
| DFW | Dallas/Fort Worth | 135,550 | +21.25 | +15.94 | -5.30 | 56.38% | 6.47% | 9.754 | 10.090 | 11.625 | +0.576 |
| IAH | Houston | 81,099 | +17.44 | +12.13 | -5.31 | 56.62% | 6.39% | 9.681 | 9.941 | 11.639 | -0.010 |
| DTW | Detroit Metro | 82,205 | +11.05 | +4.85 | -6.20 | 57.86% | 6.20% | 9.533 | 9.999 | 12.020 | -1.160 |
| CLT | Charlotte Douglas | 103,477 | +19.05 | +14.34 | -4.71 | 53.23% | 6.61% | 9.510 | 9.881 | 11.270 | -0.573 |
| LAS | Las Vegas | 121,560 | +13.14 | +6.78 | -6.36 | 59.54% | 5.69% | 9.494 | 9.851 | 11.887 | +0.906 |
| RDU | Raleigh-Durham | 52,013 | +12.59 | +7.02 | -5.57 | 58.19% | 6.65% | 9.491 | 9.832 | 11.784 | -0.292 |
| CLE | Cleveland | 33,551 | +10.37 | +4.13 | -6.23 | 59.35% | 6.02% | 9.460 | 9.964 | 11.981 | -0.014 |
| CVG | Cincinnati (Amazon Air) | 33,205 | +10.39 | +5.15 | -5.24 | 56.84% | 6.76% | 9.460 | 9.969 | 11.782 | -0.445 |
| TPA | Tampa | 59,837 | +14.56 | +10.27 | -4.29 | 54.17% | 6.90% | 9.410 | 9.700 | 11.220 | -1.133 |
| BWI | Baltimore/Washington | 57,640 | +14.87 | +7.54 | -7.33 | 63.24% | 5.34% | 9.362 | 9.891 | 12.610 | -0.616 |
| SLC | Salt Lake City | 70,013 | +10.88 | +5.41 | -5.47 | 56.46% | 6.35% | 9.321 | 9.716 | 11.429 | -0.463 |
| MEM | Memphis (FedEx Hub) | 18,576 | +10.63 | +5.01 | -5.62 | 59.45% | 6.01% | 9.163 | 9.568 | 11.500 | +0.392 |
| PIT | Pittsburgh | 34,869 | +8.89 | +3.19 | -5.70 | 56.98% | 6.09% | 9.123 | 9.666 | 11.536 | -0.395 |
| MKE | Milwaukee | 26,103 | +10.73 | +4.86 | -5.87 | 58.79% | 6.08% | 9.108 | 9.816 | 11.741 | -0.478 |
| SDF | Louisville (UPS Hub) | 19,719 | +9.74 | +5.41 | -4.32 | 53.85% | 6.87% | 9.096 | 9.565 | 11.009 | -1.027 |
| IND | Indianapolis (FedEx Hub) | 39,810 | +9.02 | +3.42 | -5.60 | 57.79% | 5.79% | 8.947 | 9.503 | 11.340 | +0.014 |
| DEN | Denver | 158,608 | +14.07 | +8.44 | -5.62 | 58.36% | 6.07% | 8.846 | 9.454 | 11.422 | -0.207 |
| BNA | Nashville | 70,550 | +12.04 | +6.69 | -5.35 | 56.47% | 5.36% | 8.764 | 9.015 | 10.845 | -0.916 |
| AUS | Austin | 65,613 | +15.06 | +9.70 | -5.36 | 55.78% | 5.22% | 8.757 | 8.872 | 10.602 | +0.426 |
| PDX | Portland | 45,164 | +8.97 | +4.47 | -4.49 | 50.97% | 5.60% | 8.750 | 9.026 | 10.286 | -0.297 |
| MCI | Kansas City | 39,011 | +9.55 | +4.72 | -4.83 | 54.57% | 5.72% | 8.695 | 8.949 | 10.603 | -0.757 |
| ATL | Atlanta Hartsfield | 163,095 | +12.72 | +8.61 | -4.11 | 50.28% | 5.69% | 8.538 | 8.701 | 9.998 | -2.131 |
| PHX | Phoenix Sky Harbor | 118,045 | +11.64 | +5.93 | -5.71 | 56.07% | 4.37% | 8.426 | 8.567 | 10.444 | -0.331 |
| STL | St. Louis | 45,386 | +11.97 | +6.43 | -5.55 | 58.23% | 4.89% | 8.214 | 8.462 | 10.507 | -0.308 |
| ONT | Ontario CA (Freight Hub) | 21,524 | +9.37 | +3.60 | -5.77 | 57.66% | 4.27% | 8.045 | 8.318 | 10.287 | +0.602 |
| SMF | Sacramento | 42,195 | +9.33 | +4.16 | -5.16 | 55.08% | 3.87% | 7.361 | 7.545 | 9.338 | +0.142 |

Mean airborne recovery spans `2.58x` from `JFK` (`-9.48` min) to `SAN` (`-3.67` min). Congested Northeast gateways carry the highest errors (`JFK` `13.32` min is `81%` higher than `SMF` `7.36` min). Opposite directions on the same airport pair (`models/corridor_asymmetry.csv`) diverge by up to `9.01` min (`SDF` to `BOS`), `8.24` min (`TPA` to `SFO`), `8.12` min (`SLC` to `SFO`), and `7.81` min (`DCA` to `JFK`).

**By actual delay bucket (`models/error_by_bucket.csv`, lower-edge-inclusive `>= 15` min):**

| Actual delta delay | Flights | Share | GBT MAE | Lane-mean MAE | No-change MAE | GBT bias |
|---|---:|---:|---:|---:|---:|---:|
| Early >15 min | 651,055 | 21.4% | 14.41 | 15.60 | 22.20 | +14.40 |
| Early 5 to 15 min | 1,089,815 | 35.8% | 4.58 | 4.70 | 10.31 | +3.87 |
| Within 5 min | 782,469 | 25.7% | 5.42 | 4.78 | 2.61 | -4.65 |
| Late 5 to 15 min | 306,534 | 10.1% | 14.07 | 14.61 | 8.67 | -13.85 |
| Late >15 min (`>= 15`) | 211,439 | 7.0% | 32.16 | 35.48 | 29.48 | -32.06 |

Bias equals prediction minus actual, so negative bias means the model under-predicted delay. The overall `18.8%` MAE reduction comes from the `57.2%` (`1,740,870`) of flights that recover more than `5` minutes airborne. On flights losing `>= 15` min airborne (`7.0%` inclusive; `6.4%` strictly `> 15` min), GBT under-predicts by `32.06` min on average (`32.16` vs. `29.48` min no-change MAE, though still ahead of lane mean at `35.48` min).

**By weekday (`models/weekday_insights_2024.csv`, Spark `dayofweek`: `1=Sunday` to `7=Saturday`, strictly `> 15` min):**

| Weekday | Spark DOW | Flights | Share | Mean Dep | Mean Arr | Mean Delta | Late >15m | No-Change MAE | Lane-Mean MAE | GBT Takeoff MAE | GBT Arrival MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Monday | 2 | 460,241 | 15.13% | +13.59 | +7.58 | -6.00 | 6.02% | 11.939 | 10.025 | 9.634 | 9.611 |
| Tuesday | 3 | 423,991 | 13.94% | +10.73 | +4.38 | -6.35 | 6.02% | 12.285 | 10.213 | 9.808 | 9.776 |
| Wednesday | 4 | 420,414 | 13.82% | +11.06 | +5.20 | -5.86 | 6.35% | 12.046 | 10.163 | 9.805 | 9.779 |
| Thursday | 5 | 446,240 | 14.67% | +14.22 | +9.09 | -5.13 | 7.06% | 11.880 | 10.259 | 9.895 | 9.868 |
| Friday | 6 | 451,537 | 14.85% | +15.84 | +10.59 | -5.26 | 6.89% | 11.921 | 10.282 | 9.906 | 9.882 |
| Saturday | 7 | 392,118 | 12.89% | +13.37 | +6.90 | -6.47 | 6.05% | 12.355 | 10.316 | 9.833 | 9.806 |
| Sunday | 1 | 446,771 | 14.69% | +15.37 | +9.57 | -5.79 | 6.30% | 11.926 | 10.113 | 9.723 | 9.702 |

Tuesday (`+4.38` min arrival delay) and Wednesday (`+5.20` min) are cleanest. Thursday records the peak severe airborne loss rate (`7.06%`), and Friday records the highest mean arrival delay (`+10.59` min). GBT beats both baselines on every weekday under both arrival and takeoff weather.

**By hour, month, and real-flight UTC walkthrough (`models/error_by_hour.csv`, `models/monthly_insights_2024.csv`, `models/real_flight_walkthrough_2024.json`):**

- Hourly MAE peaks for late-evening departures at `22:00` to `00:00` UTC (`10.40` to `10.65` min) and troughs around `09:00` to `10:00` UTC (`8.52` to `8.70` min).
- Monthly MAE spans `8.75` min (`October`) to `10.74` min (`January`). `October` is calmest (`-1.34` min arrival delay, `4.18%` strictly `> 15` min loss), whereas convective weather pushes `July` arrival delay to `+20.34` min, compresses `May` recovery to `-3.94` min, and lifts severe losses to `8.14%` (`May`) and `7.96%` (`July`).
- On the concrete UTC join trace (`AS 41`, `JFK` to `SFO`, `2,586` mi, Dec 22, 2024), leaving `19` min late at `22:17` UTC and crossing midnight to `04:12` UTC on Dec 23 aligns `KJFK` `22:00` UTC (`VFR`, `6.2 m/s`, `22 km` ceiling) with `KSFO` `04:00` UTC (`MVFR`, `4.6 m/s`, `701 m` ceiling) or `KSFO` `22:00` UTC (`MVFR`, `914 m`). The flight actually recovered `13` min (`ArrDelay = +6` min). Tuned GBT predicts `-10.10` min with arrival weather (`2.90` min error) and `-14.27` min with takeoff-only weather (`1.27` min error), versus `13.0` min error for no-change.

## 4. Pipeline benchmark

The benchmark covers 12 configurations and 4 steady-state micro-batches per configuration (`48` batches total), recorded on the earlier `24`-hub pipeline before expanding to `40` hubs (`hub_count = 24` in `benchmark/results/benchmark_summary.csv`). Config labels follow `c<cores>_sp<shuffle partitions>_r<producer rate>_mo<max offsets per trigger>`.

| Config | Mean throughput (rec/s) | p50 batch (ms) | p95 batch (ms) | Median p95 E2E latency (ms) |
|---|---|---|---|---|
| c4_sp8_r5000_mo20000 | 4,448 | 3,481 | 3,923 | 8,967 |
| c2_sp8_r5000_mo20000 | 3,640 | 4,525 | 5,404 | 13,041 |
| c2_sp64_r5000_mo20000 | 3,484 | 4,172 | 5,274 | 12,019 |
| c4_sp8_r5000_mo5000 | 1,900 | 2,405 | 4,406 | 11,252 |
| c2_sp64_r5000_mo5000 | 1,743 | 2,636 | 4,849 | 12,536 |
| c2_sp64_r1000_mo20000 | 1,376 | 2,627 | 4,349 | 7,581 |
| c4_sp8_r1000_mo5000 | 1,352 | 2,305 | 3,207 | 6,382 |
| c4_sp8_r1000_mo20000 | 1,337 | 2,293 | 3,217 | 6,530 |
| c2_sp8_r5000_mo5000 | 1,335 | 3,098 | 4,325 | 12,215 |
| c2_sp64_r1000_mo5000 | 1,299 | 2,786 | 4,034 | 7,501 |
| c2_sp8_r1000_mo5000 | 1,273 | 3,145 | 5,116 | 9,712 |
| c2_sp8_r1000_mo20000 | 1,203 | 2,919 | 3,970 | 7,392 |

What the data supports:

- **Peak throughput.** `c4_sp8_r5000_mo20000` sustains `4,448` records/s (`hub_count = 24`).
- **Batch compute versus end-to-end latency.** On `c4_sp8_r5000_mo20000`, Spark micro-batch compute stays fast (`p50 = 3.48` s, `p95 = 3.92` s), while end-to-end `p95` latency (`8.97` s; `6.38` to `13.04` s across the sweep) includes Kafka queue wait time ahead of each micro-batch trigger.
- **CPU core scaling.** Moving from `2` to `4` cores at `sp8`, `r5000`, `mo20000` lifts throughput `22%` (`3,640` to `4,448` rec/s).
- **Shuffle partitions.** Comparing `sp8` (`3,640` rec/s) to `sp64` (`3,484` rec/s) at `2` cores and `mo20000` stays within `5%`, while smaller batches (`mo5000`) show higher run-to-run noise across 4 batches.
- **Producer rate versus capacity ceiling.** At `1,000` rec/s every configuration clusters between `1,203` and `1,376` rec/s because arrival pacing limits intake. Only `5,000` rec/s runs saturate the stream processor.
- **Micro-batch cap amortization.** At `5,000` rec/s, raising `maxOffsetsPerTrigger` from `5,000` to `20,000` lifts throughput `2.0x` to `2.7x` (`1,335` to `3,640` rec/s at `2` cores) by amortizing Parquet commit overhead.

## 5. Automated correctness suite

`pytest` collects `86` tests across `11` files in `.github/workflows/ci.yml` (`76` pure-Python checks plus `10` Spark JVM integration tests).

| Area | Tests | Verified behavior |
|---|---|---|
| Repeat-safe Gold writes | 3 (`test_dedupe_spark.py`, Spark) | Drops intra-batch duplicates and rows already in Gold; replaying a batch adds `0` rows |
| Error analysis tables | 2 (`test_error_analysis_spark.py`, Spark) | Validates per-bucket and per-hub MAE, bias, and baseline aggregations |
| Live Spark processing and GBT parity | 5 (`test_live_processor_spark.py`, Spark) | Snapshot isolation, `icao24` dedupe, zero-traffic hub emission, multi-hour and `STOP:EQ` FAA parsing, and pure-Python `SparkGBTModel` parity within `1e-9` |
| Live radar, FAA parser, `SparkGBTModel`, producer | 22 (`test_live_radar_and_producer.py`) | Snapshot-anchored FAA freshness, multi-hour GDP and `STOP:EQ` ranges, `HTTP 429` cooldowns, sink isolation, `120s` weather polling, 90-tree parity (`1e-12`), directional `lane_mean.parquet` lookup, and benchmark CSV loading |
| Train/serve, tuning, and 40-hub contracts | 17 (`test_pipeline_contracts.py`) | Canonical 40-hub registry parity, local `flight_date` UTC rollovers, overfitting gates, dynamic UI counts, and `UTC` session config across Spark builders |
| Config consistency | 10 (`test_config.py`) | Both configs list all `8` weather features, stream year is disjoint from train years, 40-hub YAML parity, and `2024` NOAA station coverage |
| Output isolation and reset | 9 (`test_stream_utils.py`) | Isolated benchmark output roots and atomic `--reset` guardrails |
| Dashboard story helpers | 9 (`test_dashboard_helpers.py`) | Weather buckets, narrative copy, thin-lane filtering, and benchmark headlines |
| Model insight helpers | 6 (`test_model_insights.py`) | Feature group totals, 40-hub MAE gain ordering, and empty-table edge cases |
| Benchmark and live parity | 3 (`test_benchmark_summary_matches_evaluation.py`, `test_live_vs_historical.py`) | Verifies Section 4 matches `benchmark_summary.csv` and live summary states caveats |

## 6. Limitations mapped to study objectives

1. **Excluded cancellations (Obj. 1, 3).** BTS filtering (`Cancelled == 0`, `Diverted == 0`) retains completed flights only. Heavy cancellations under dense fog remove the worst legs, causing `LIFR` (`11.31%` severe loss, `+13.27` min arrival delay) to appear milder than `IFR` (`12.29%`, `+15.48` min) in Section 3.3.
2. **Freight proxy (All).** Commercial flights stand in for proprietary night-sort cargo and trucking telematics, though `<= 9.46` min MAE across all five express cargo hubs (`CVG`, `MEM`, `SDF`, `IND`, `ONT`) provides partial proxy support.
3. **Severe-tail miss and 2024 validation overlap (Obj. 4).** Flights losing `>= 15` min airborne (`7.0%` inclusive; `6.4%` strictly `> 15` min) suffer `32.16` min GBT MAE (`-32.06` min bias) versus `29.48` min for no-change, confirming regression is an ETA adjuster rather than a storm alarm. In addition, `scripts/tune_gbt.py` selected depth `8` on `2024` rather than a separate `2025` blind test year.
4. **Observed arrival weather, re-scoring without retraining, and no bootstrap intervals (Obj. 3, 4).** Training joins observed NOAA arrival-hour readings rather than archived TAF forecasts (`1.12%` depth-5 upper bound). The `9.799`-min takeoff test re-scores the arrival-trained 90-tree GBT rather than retraining on takeoff weather, and no bootstrap confidence intervals were computed.
5. **24-hub 4-batch benchmark and exploratory live sample (Obj. 5).** `benchmark/results/benchmark_summary.csv` (`hub_count = 24`) measures `4` micro-batches per config on the earlier `24`-hub pipeline, with Kafka queue wait included in end-to-end latency; a longer `40`-hub soak test remains future work. The `505`-flight Nov 5 to 6 live sample reflects one calm evening scored by the midterm proxy rather than storm-day Spark GBT validation.
6. **Clear-sky 3/6 stress ceiling and dispatch feedback (Obj. 5).** Summing weather (`0` to `3`) and FAA (`0` to `3`) severity caps clear-sky (`VFR`) nationwide FAA groundings at `3/6` (`Strained`) rather than `Severe` (`5` to `6`), requiring an explicit outage override. Post-takeoff ground decisions cannot change an airborne plane's landing time, though slow dock turns propagate into later rotations.

## 7. Live validation and Nov 13 FAA grounding audit

### 7.1 Exploratory live check (Nov 5 to 6, 2026)

`models/live_vs_historical.csv` and `models/live_vs_historical.json` archive `505` landed FlightAware AeroAPI flights across `11` sessions on one calm evening (`2026-11-05T21:20:59Z` to `2026-11-06T02:18:38Z`), compared against the `3,041,312`-flight `2024` validation set. Those archived rows were scored by the midterm rule proxy before `live/aeroapi_predictor.py` switched to pure-Python `SparkGBTModel` (`models/gbt_pipeline_v1`) for all new captures.

| Model | Features | Live MAE (`505` calm-evening flights) | 2024 Val MAE (`3,041,312` flights) | Live vs. no-change | 2024 vs. no-change |
|---|---:|---:|---:|---:|---:|
| Baseline 1: Predict 0 (No Change) | 0 | 12.19 | 12.04 | 0.0% | 0.0% |
| Baseline 2: Historical Route Mean | 1 | 9.66 | 10.19 | +20.7% | +15.4% |
| Live: Nov 5 to 6 proxy / 2024: Tuned Spark GBT (`90` trees, depth `8`) | 14 | 9.67 | 9.77 | +20.7% | +18.8% |

On that calm evening, `77.2%` of flights recovered time airborne (mean `-8.45` min; only `12` flights lost `> 15` min), and the midterm proxy (`9.67` min) matched the route average (`9.66` min). Treat this sample as an exploratory sanity check separate from the `2024` Spark GBT evaluation.

### 7.2 Nov 13, 2026 nationwide FAA grounding audit (`models/nov13_outage_summary.json`)

On November 13, 2026, a nationwide FAA telecom outage halted departures across U.S. airspace while `live/live_producer.py --record` captured OpenSky, FAA NAS, and NWS METAR feeds across all `40` hubs:

- **Pre-outage capture.** `live_session_20261113T151832Z.jsonl` (`15:18:32Z` to `20:53:30Z`, `335.0` min, `17` OpenSky snapshots, `109,441` flight records, `482` FAA records, `877` weather records).
- **Outage capture.** `live_session_20261113T231609Z.jsonl` (`23:16:09Z` to `23:47:09Z`, `31.0` min, `13` OpenSky snapshots, `15,050` flight records, `372` FAA records, `640` weather records).

**Measured airspace traffic drop (`100 km` radius around 40 hubs):**

| Comparison | Before (UTC) | After (UTC) | Absolute drop | Relative drop |
|---|---:|---:|---:|---:|
| Opening to opening (`<= 100 km` of 40 hubs) | 2,611 (`15:18:33Z`) | 533 (`23:16:10Z`) | -2,078 | -79.6% (`79.59%`) |
| Opening to opening (U.S. airborne total) | 5,923 (`15:18:33Z`) | 1,278 (`23:16:10Z`) | -4,645 | -78.4% (`78.42%`) |
| Peak to trough (`<= 100 km` of 40 hubs) | 3,054 (`18:58:15Z`) | 436 (`23:46:09Z`) | -2,618 | -85.7% (`85.72%`) |
| Opening to trough (`<= 100 km` of 40 hubs) | 2,611 (`15:18:33Z`) | 436 (`23:46:09Z`) | -2,175 | -83.3% (`83.30%`) |

**Captured outage-session FAA hub events (`live_session_20261113T231609Z.jsonl`):**

Live auditing caught and fixed three FAA duration-parsing and severity bugs (multi-hour `"X hours and Y minutes"` strings, min-max range midpoints on `General Arrival/Departure Delay Info`, and `STOP:EQ` reason escalation), locked down in `tests/test_live_radar_and_producer.py` and `tests/test_live_processor_spark.py`.

| Hub | Hub name | FAA delay program | Peak reason | Peak parsed delay | FAA severity | Weather at peak | Max hub stress |
|---|---|---|---|---:|---:|---|---|
| EWR | Newark Liberty | General Arrival/Departure Delay Info | `EQ:FAA` | 188.0 min (`3h 1m` to `3h 15m`) | 3 | MVFR (sev 1) | 4/6 (`Strained`) |
| ORD | Chicago O'Hare | General Arrival/Departure Delay Info | `EQ:FAA` | 188.0 min (`3h 1m` to `3h 15m`) | 3 | VFR (sev 0) | 3/6 (`Strained`) |
| IAH | Houston | General Arrival/Departure Delay Info | `TM Initiatives:STOP:EQ` | 173.0 min (`2h 46m` to `3h`) | 3 | VFR (sev 0) | 3/6 (`Strained`) |
| SFO | San Francisco | Ground Delay Programs | `wind` | 138.0 min avg (`11h 30m` max) | 3 | VFR (sev 0) | 3/6 (`Strained`) |
| SAN | San Diego | Ground Delay Programs | `airport volume` | 34.0 min avg (`1h 21m` max) | 2 | VFR to IFR (sev 0 to 2) | 4/6 (`Strained`; `2/6 Watch` at opening) |
| BOS | Boston Logan | Ground Delay Programs | `airport volume` | 26.0 min avg (`1h 43m` max) | 2 | VFR (sev 0) | 2/6 (`Watch`) |

Clear `VFR` skies contributed `0` weather points during the grounding, capping `ORD`, `IAH`, and `SFO` at `3/6` (`Strained`) despite `2` to `3` hour FAA stops and a `79.6%` to `85.7%` traffic collapse. Production alert logic needs a non-weather critical-outage override whenever FAA issues `STOP:EQ` or multi-hour equipment stops.

## 8. Reproduce all results

```bash
python -m pytest -v                                                              # Full 86-test suite (Linux or Colab)
python -m pytest --ignore=tests/test_dedupe_spark.py --ignore=tests/test_error_analysis_spark.py --ignore=tests/test_live_processor_spark.py -q
python pipeline/01_batch_train.py --config config/pipeline_config_colab.yaml --cache-dir /content/cache_40hubs
python scripts/tune_gbt.py --config config/pipeline_config_colab.yaml --cache-dir /content/cache_40hubs
python pipeline/04_error_analysis.py --config config/pipeline_config_colab.yaml  # 40-hub error tables
python scripts/compute_final_insights.py                                         # Takeoff weather, monthly, corridor tables
python scripts/compute_v3_tables.py                                              # Weather, weekday, 40-hub, stability, walkthrough, Nov 13 audit
python benchmark/run_benchmark.py --config config/pipeline_config_colab.yaml     # Streaming benchmark
python live/eval_live_vs_historical.py                                           # Live vs. 2024 summary (requires data/live_recordings)
```

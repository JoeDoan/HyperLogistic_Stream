# EVALUATION.md: HyperLogistics-Stream

> COMP-SCI 5540 (UMKC, Fall 2026). All accuracy, ablation, tuning, temporal-stability, weather-regime,
> weekday, 40-hub, walkthrough, and live-outage tables come directly from committed outputs in `models/`
> (`training_metrics.json`, `ablation.csv`, `tuning_results.csv`, `takeoff_weather_ablation.csv`,
> `temporal_stability_2024.csv`, `weather_regime_insights.csv`, `wind_tier_insights.csv`,
> `weekday_insights_2024.csv`, `hub_summary_40.csv`, `corridor_asymmetry.csv`, `monthly_insights_2024.csv`,
> `error_by_*.csv`, `live_vs_historical.*`, `real_flight_walkthrough_2024.json`, and
> `nov13_outage_summary.json`). Section 4's 12-configuration Colab streaming sweep comes from
> `benchmark/results/benchmark_summary.csv`, and test counts come from `pytest`.

## 1. What is evaluated

Evaluation mirrors the Five Study Objectives from the Final Report across one Core Pillar (Objectives 1 to 3) and two extension layers (Objective 4 and Objective 5):

| Objective / Question | Evidence | Section |
|---|---|---|
| Objective 1: How do schedule padding and corridor asymmetry vary across all 40 U.S. hubs? | `models/hub_summary_40.csv`, `models/corridor_asymmetry.csv` | 3.1 |
| Objective 2: How do delays compound by hour, weekday, month, and across 2024 halves? | `models/weekday_insights_2024.csv`, `models/monthly_insights_2024.csv`, `models/temporal_stability_2024.csv`, `models/error_by_hour.csv` | 2.2, 3.1 |
| Objective 3: Which destination weather regimes drive volume versus per-flight severity? | `models/weather_regime_insights.csv`, `models/wind_tier_insights.csv` | 3.0d |
| Objective 4: Does takeoff-time GBT beat baselines without look-ahead or overfitting? | `models/training_metrics.json`, `models/ablation.csv`, `models/tuning_results.csv`, `models/takeoff_weather_ablation.csv`, `models/error_by_*.csv` | 2, 3.0 to 3.1 |
| Objective 5: How does Kafka-to-Spark streaming scale, and how did live alerts perform during the Nov 13, 2026 FAA grounding? | `benchmark/results/benchmark_summary.csv`, `models/live_vs_historical.*`, `models/nov13_outage_summary.json`, `tests/` | 4, 5, 8, 8b |
| What can we **not** claim? | Mapped explicitly to Objectives 1 to 5 | 6 |

The modeling target is `delta_delay = ArrDelay - DepDelay` (in minutes). Commercial flights serve as a public proxy for middle-mile freight movement across the 40 U.S. hubs in `config/hubs.py`.

**How the evaluation works**

- **Chronological split and validation role.** Models train on 2018, 2019, 2021, 2022, and 2023 (`14,384,130` completed hub-to-hub flights across 40 U.S. hubs; 2020 is excluded due to pandemic schedule collapse). Year 2024 (`3,041,312` flights across `1,388` directional lanes) serves as the **2024 chronological validation set**. It is strictly out-of-time relative to all training rows and route priors, and `scripts/tune_gbt.py` used it to select the depth-8 GBT champion from five coarse candidate configurations. Section 2.2 checks temporal stability across all four 2024 quarters and across H1 versus H2 to verify that gains hold uniformly across the year.
- **Metrics.** MAE is mean absolute arrival-time error in minutes (lower is better). RMSE penalizes large tail misses more heavily. "Better than no change" means lower MAE than assuming departure delay carries unchanged to arrival (`delta_delay = 0`).
- **Same yardstick everywhere.** Both baselines, Random Forest, default depth-5 GBT, and the tuned depth-8 GBT (under both arrival-time and takeoff-time destination weather) are scored on the exact same `3,041,312` flights from 2024. Weather-regime and wind-tier tables cover the `3,034,193` flights (`99.8%`) with matched destination NOAA ISD observations.
- **Live checks.** Section 8 summarizes the archived Nov 5 to 6 exploratory check (`505` landed FlightAware flights scored by the midterm proxy before wiring pure-Python `SparkGBTModel`), and Section 8b audits the Nov 13, 2026 nationwide FAA grounding captured in two live JSONL recordings.

## 2. Model vs. baselines (40 U.S. hubs)

Train on 2018, 2019, 2021, 2022, and 2023 (`14,384,130` flights). Validate chronologically on 2024 (`3,041,312` flights). MAE and RMSE are in minutes; lower is better.

| Model | Features | Train MAE | Val MAE | Val RMSE | vs. "no change" |
|---|---|---|---|---|---|
| Baseline 1: predict 0 (no change) | 0 | 11.846 | 12.042 | 15.801 | 0.0% |
| Baseline 2: training lane mean (1,388 lanes) | 1 | 9.905 | 10.193 | 14.614 | 15.4% better |
| Random forest, full weather (100 trees, depth 5) | 14 | 9.800 | 10.079 | 14.459 | 16.3% better |
| GBT default, full weather (50 trees, depth 5) | 14 | 9.671 | 9.940 | 14.155 | 17.5% better |
| Tuned GBT, takeoff-time dest weather (90 trees, depth 8) | 14 | n/a | 9.799 | 13.859 | 18.6% better |
| **Tuned GBT champion, arrival-time dest weather (`iter4`, 90 trees, depth 8)** | 14 | **9.469** | **9.774** | **13.822** | **18.8% better** |

Reading it plainly:

- Knowing the directional **origin-destination lane** removes most of the raw error (`12.042` down to `10.193` min, or `1.85` of the `2.27` minutes gained by the tuned GBT).
- On `14.38M` training rows, the default depth-5 GBT slightly underfit (`9.940` val MAE). Regularized depth-8 capacity (`maxDepth=8`, `maxIter=90`, `stepSize=0.07`, `maxBins=128`, `minInstancesPerNode=500`, `subsamplingRate=0.8`) lowers 2024 validation MAE to **9.774 min**, beating the lane-mean baseline by **0.420 min (4.12%)** and Random Forest by **0.305 min**.
- Overfitting remained minimal: `baseline_lane_mean` already shows a `+0.288` min temporal shift between 2018 to 2023 (`9.905`) and 2024 (`10.193`), and the tuned GBT's train-to-validation gap is `+0.304` min (`+0.016` min excess gap).

### 2.1 The models and three serving paths in this project

| Component / Path | Model or logic | Where it runs | Operational role and verification |
|---|---|---|---|
| **Baseline 1: no change** | Predicts `delta_delay = 0` (`ArrDelay = DepDelay`) | Anywhere | Floor representing static departure-delay flight boards |
| **Baseline 2: lane mean** | Training-only directional `Origin -> Dest` mean `delta_delay` (`1,388` lanes) | Spark and Python (`models/lane_mean.parquet`) | Quantifies static schedule padding per corridor |
| **Random forest baseline** | 100-tree `RandomForestRegressor` (depth 5, 14 features) | Spark (`models/rf_pipeline_v1`) | Bagging comparison baseline (`10.079` min val MAE) |
| **Path 1: Historical Replay** | Spark MLlib `GBTRegressor` (`models/gbt_pipeline_v1`, 90 trees, depth 8) | `pipeline/03_stream_processor.py` (Spark Structured Streaming) | Scores replayed 2024 Kafka flights with broadcast-joined NOAA weather and `lane_mean.parquet`; writes deduplicated Gold Parquet |
| **Path 2: Live Radar Alerts** | NWS METAR classification, FAA delay severity parser, OpenSky 100 km proximity, and `Today vs. Typical` baseline join (`models/baseline_hub_hour_dow.{parquet,csv}`) | `pipeline/04_live_processor.py` (Spark Structured Streaming) | Monitors live hub disruption stress (`0` to `6`) across 40 hubs **without invoking the GBT model** |
| **Path 3: Live Flight ETA Scoring** | Pure-Python NumPy `SparkGBTModel` loader (`live/spark_gbt_scorer.py`) running `models/gbt_pipeline_v1` directly with `models/lane_mean.parquet` | `live/aeroapi_predictor.py` (zero-JVM Python) | Upgraded from the archived Nov 5 to 6 exploratory midterm rule proxy so all new AeroAPI captures run the exact 90-tree Spark GBT. Verified within `1e-9` of PySpark in `tests/test_live_processor_spark.py` and to `0.000` min MAE/bias across all 40 hubs on 2024 (`3,041,312` flights) when matching Spark's `0.0` unseen-lane fill (`scripts/compute_v3_tables.py`) |

### 2.2 2024 H1/H2 and quarterly temporal stability (`models/temporal_stability_2024.csv`)

Because `scripts/tune_gbt.py` selected the depth-8 champion on the 2024 validation set, we check whether the tuned model holds its gain across every season and across both halves of 2024 (using Spark's `0.0` unseen-lane fill, `pct_late_gt_15` strictly `> 15` min):

| Period | Flights | Mean ArrDelay | Mean Delta | Late >15m (%) | No-Change MAE | Lane-Mean MAE | GBT Takeoff Wx MAE | GBT Arrival Wx MAE | Arrival Gain (%) | Takeoff Gain (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 (Jan-Mar) | 702,051 | +5.88 | -6.39 | 6.52% | 12.686 | 10.778 | 10.203 | 10.185 | 19.72% | 19.57% |
| Q2 (Apr-Jun) | 781,551 | +11.76 | -4.91 | 7.02% | 11.758 | 10.203 | 9.892 | 9.870 | 16.06% | 15.87% |
| Q3 (Jul-Sep) | 786,106 | +11.37 | -5.08 | 6.86% | 11.738 | 10.000 | 9.701 | 9.661 | 17.70% | 17.35% |
| Q4 (Oct-Dec) | 771,604 | +1.42 | -6.99 | 5.17% | 12.055 | 9.848 | 9.438 | 9.417 | 21.88% | 21.71% |
| **H1 (Jan-Jun)** | **1,483,602** | **+8.98** | **-5.61** | **6.78%** | **12.197** | **10.475** | **10.039** | **10.019** | **17.86%** | **17.69%** |
| **H2 (Jul-Dec)** | **1,557,710** | **+6.44** | **-6.02** | **6.02%** | **11.895** | **9.925** | **9.571** | **9.540** | **19.80%** | **19.54%** |
| **Full 2024** | **3,041,312** | **+7.68** | **-5.82** | **6.39%** | **12.042** | **10.193** | **9.799** | **9.774** | **18.84%** | **18.63%** |

The tuned GBT beats both baselines in every quarter and in both halves of 2024, and takeoff-time destination weather tracks arrival-time weather within `0.02` to `0.04` min in every period.

## 3. Weather ablation, tuning, weather regimes, and error analysis

### 3.0 Weather ablation (fixed depth-5 GBT across 40 hubs, `models/ablation.csv`)

| Step | Added features | Val MAE | Val RMSE | Gain vs. no weather |
|---|---|---:|---:|---:|
| `gbt_no_weather` | none (6 lane + schedule features) | 10.053 | 14.330 | 0.00% |
| `gbt_dest_wind_vis_temp` | + destination wind, visibility, temperature | 10.017 | 14.278 | 0.36% |
| `gbt_dest_plus_ceiling` | + destination ceiling | 10.005 | 14.259 | 0.48% |
| `gbt_full_weather` | + origin wind, visibility, ceiling, temperature | **9.940** | **14.155** | **1.12%** |

### 3.0b Controlled 5-stage GBT tuning (`scripts/tune_gbt.py`, `models/tuning_results.csv`)

| Stage | Hyperparameters (`depth / trees / lr / bins / minLeaf / subsample`) | Train MAE | Val MAE | Val RMSE | Excess gap | Outcome |
|---|---|---:|---:|---:|---:|---|
| `iter0_baseline_default` | `5 / 50 / 0.10 / 32 / 1 / 1.0` | 9.671 | 9.940 | 14.155 | -0.018 | Baseline |
| `iter1_fine_bins_128` | `5 / 50 / 0.10 / 128 / 100 / 1.0` | 9.673 | 9.950 | 14.170 | -0.011 | Rejected (no depth gain) |
| `iter2_depth6_leaf200` | `6 / 65 / 0.10 / 128 / 200 / 1.0` | 9.586 | 9.869 | 14.019 | -0.005 | Accepted (`-0.071` min) |
| `iter3_depth7_stochastic` | `7 / 85 / 0.08 / 128 / 300 / 0.8` | 9.514 | 9.809 | 13.895 | +0.007 | Accepted (`-0.131` min) |
| **`iter4_depth8_capacity_probe`** | **`8 / 90 / 0.07 / 128 / 500 / 0.8`** | **9.469** | **9.774** | **13.822** | **+0.016** | **Champion (`-0.167` min)** |
| `iter5_adaptive_refinement` | `8 / 115 / 0.055 / 128 / 600 / 0.8` | 9.473 | 9.776 | 13.829 | +0.015 | Rejected (plateau `+0.003`) |

**Finding:** Adding all eight weather features lowers average 2024 MAE by **0.112 min (1.12%)** on the fixed depth-5 GBT, and regularized depth-8 capacity adds another **0.167 min** (`9.940` down to `9.774` min). Tree split importances on the depth-8 GBT assign `0.200` to the eight weather columns and `0.426` to schedule time-of-day and weekday columns. Because continuous columns offer more split candidates than the single pre-aggregated `LaneMeanDelay` column (`0.054` split share), the ablation table is the reliable measure of average weather lift.

### 3.0c Takeoff-time destination weather check (`models/takeoff_weather_ablation.csv`)

Historical training and the `1.12%` depth-5 weather ablation join observed destination NOAA ISD weather at `sched_arr_hour_utc` (1 to 6 hours after takeoff), which acts as an oracle upper bound on arrival-weather forecasts. To verify zero look-ahead performance at wheels-off, `scripts/compute_final_insights.py` and `scripts/compute_v3_tables.py` re-score the frozen 90-tree champion GBT on all `3,041,312` flights in 2024 using destination NOAA weather observed strictly at **`wheels_off_hour_utc`** (known at takeoff):

| Condition (`3,041,312` 2024 flights) | Val MAE (min) | Val RMSE (min) | Gain vs. No-Change |
|---|---:|---:|---:|
| Baseline 1: No-Change (`delta = 0`) | 12.0424 | 15.8007 | 0.00% |
| Baseline 2: Historical Route Mean | 10.1923 | 14.6128 | 15.36% |
| **Tuned GBT (Takeoff-Time Dest Weather)** | **9.7986** | **13.8592** | **18.63%** |
| Tuned GBT (Arrival-Time Dest Weather) | 9.7730 | 13.8218 | 18.84% |

*(Note: `takeoff_weather_ablation.csv` fills rare unseen 2024 lanes with the training mean lane delay, giving `9.7730` arrival / `9.7986` takeoff; matching Spark's `0.0` unseen-lane fill in `temporal_stability_2024.csv` gives `9.7735` arrival / `9.7992` takeoff, matching PySpark's `9.7735` to `0.000` min across all 40 hubs.)*

- **98.9% gain retention without look-ahead:** Switching destination weather from arrival hour (`9.773` min) to takeoff hour (`9.799` min) costs only `0.026` min MAE (`0.037` min RMSE), retaining **98.9%** of the total improvement over no-change (`2.244 / 2.269` min).
- **Where weather matters:** While weather adds `1.12%` to overall average MAE (where 88.4% of flights land in clear VFR skies), its operational leverage sits in storm tails, low ceilings, and high winds (Section 3.0d). Under LIFR ceilings, takeoff-time weather (`11.619` min MAE) slightly beats arrival-time weather (`11.666` min) because coastal fog and ground delay programs often exist before pushback.

### 3.0d Three-way weather-regime and wind-tier synthesis (`models/weather_regime_insights.csv`, `models/wind_tier_insights.csv`)

Stratifying the `3,034,193` matched 2024 flights (`99.8%` NOAA destination match rate) separates **network-wide delay volume** from **per-flight disruption severity**. Severe airborne loss is defined strictly as `delta_delay > 15` min (`194,060` flights across matched records).

**By FAA destination ceiling and visibility category (`models/weather_regime_insights.csv`):**

| Flight Category | Flights | Share | Mean Dep | Mean Arr | Mean Delta | Early >5m | Late >15m | P90 Delta | NC MAE | GBT Takeoff MAE | GBT Arrival MAE | Net Arr Delay Share | Pos Arr Delay Share | Severe Loss >15m (n) | Severe Loss Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| VFR | 2,682,393 | 88.41% | +13.37 | +7.20 | -6.18 | 58.23% | 5.94% | +10.0 | 11.998 | 9.639 | 9.610 | 82.68% | 86.37% | 159,267 | 82.07% |
| MVFR | 208,705 | 6.88% | +13.31 | +9.36 | -3.95 | 51.29% | 8.51% | +14.0 | 11.997 | 10.515 | 10.501 | 8.37% | 7.33% | 17,763 | 9.15% |
| IFR | 86,917 | 2.86% | +16.99 | +15.48 | -1.51 | 46.46% | 12.29% | +19.0 | 12.920 | 11.779 | 11.752 | 5.76% | 3.95% | 10,679 | 5.50% |
| LIFR | 56,178 | 1.85% | +15.45 | +13.27 | -2.17 | 47.89% | 11.31% | +17.0 | 12.781 | 11.619 | 11.666 | 3.19% | 2.34% | 6,351 | 3.27% |

**By destination surface wind-speed tier (`models/wind_tier_insights.csv`):**

| Wind Tier | Flights | Share | Mean Dep | Mean Arr | Mean Delta | Early >5m | Late >15m | P90 Delta | Net Arr Delay Share | Pos Arr Delay Share | Severe Loss >15m (n) | Severe Loss Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `<5 m/s` Calm | 2,134,774 | 70.36% | +13.07 | +6.87 | -6.20 | 58.20% | 5.86% | +10.0 | 62.81% | 67.48% | 125,019 | 64.42% |
| `5-10 m/s` Moderate | 854,230 | 28.15% | +14.22 | +9.17 | -5.06 | 55.23% | 7.46% | +12.0 | 33.53% | 30.15% | 63,753 | 32.85% |
| `10-15 m/s` Strong | 44,470 | 1.47% | +20.79 | +18.37 | -2.42 | 49.21% | 11.48% | +18.0 | 3.50% | 2.28% | 5,105 | 2.63% |
| `>=15 m/s` Gale | 719 | 0.02% | +45.02 | +51.11 | +6.09 | 33.52% | 25.45% | +31.0 | 0.16% | 0.08% | 183 | 0.09% |

Key operational takeaways:

- **Volume versus severity:** Degraded ceiling and visibility regimes (`MVFR + IFR + LIFR`) affect `351,800` flights (`11.59%` of matched traffic) yet generate `17.32%` of net arrival delay, `13.62%` of positive arrival delay minutes, and `17.92%` (`34,793` flights) of all severe airborne losses (`> 15` min). Moving from VFR to IFR more than doubles average arrival delay (`+7.20` to `+15.48` min) and severe loss rate (`5.94%` to `12.29%`) while erasing three-quarters of normal airborne recovery (`-6.18` to `-1.51` min).
- **Gale-force severity cliff:** Destination winds `>= 15 m/s` occur on just `719` flights (`0.02%` of traffic, `0.08%` of positive arrival delay minutes) but inflict the harshest per-flight shock: average arrival delay jumps past `51.1` min, mean `delta_delay` flips from recovery to `+6.09` min net airborne loss, and `25.45%` of flights lose more than 15 minutes in the air (`P90 +31.0` min).
- **LIFR completed-flight survivor bias:** LIFR (`+13.27` min arrival delay, `-2.17` min delta, `11.31%` late `>15` min) dips slightly below IFR (`+15.48` min, `-1.51` min, `12.29%`) because completed-flight records drop cancelled and diverted trips during severe airport closures, combined with early-morning coastal fog banks and pre-departure ground stops.

### 3.1 Error analysis, weekday patterns, and full 40-hub breakdown

`pipeline/04_error_analysis.py` scores the served 90-tree champion GBT (`models/gbt_pipeline_v1`) across all `3,041,312` flights in 2024 (`40` hubs). Weighted over all hubs, its MAE is **9.774 min**, matching `models/training_metrics.json`. `scripts/compute_v3_tables.py` reproduces every hub's `mae_gbt`, `mae_lane_mean`, `mae_no_change`, `bias_gbt`, and `mean_delta_delay` to `0.000` min in pure Python.

**Threshold note (`>= 15` min vs. strictly `> 15` min):** `models/error_by_bucket.csv` (`pipeline/04_error_analysis.py`) assigns lower-edge-inclusive intervals (`delta_delay >= 15.0`), so `late >15 min` covers `211,439` flights (**7.0%** / `6.95%`). All v3 analytics tables (`hub_summary_40.csv`, `weekday_insights_2024.csv`, `temporal_stability_2024.csv`, `weather_regime_insights.csv`, `wind_tier_insights.csv`) use strictly `delta_delay > 15.0`, yielding **6.4%** (`6.39%` across all `3,041,312` flights; `6.40%` across `3,034,193` weather-matched flights).

**Full 40-hub breakdown (`models/hub_summary_40.csv`, `grouping_axis = Origin`, sorted by GBT MAE descending):**

Compare hubs by **rates and errors** (`Mean Dep`, `Mean Arr`, `Mean Delta`, `Early >5m`, `Late >15m`, and MAE) rather than raw flight counts, because commercial hub volume spans `8.8x` from `ATL` (`163,095`) to `MEM` (`18,576`).

| Hub | Hub Name | Flights (Origin) | Mean Dep | Mean Arr | Mean Delta | Early >5m | Late >15m | GBT MAE | Lane-Mean MAE | No-Change MAE | GBT Bias |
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

- **2.6x hub padding spread and universal GBT wins:** Mean airborne recovery spans `2.58x` from `JFK` (`-9.48` min) to `SAN` (`-3.67` min). Northeast airspace hubs remain hardest (`JFK` `13.32` min is `81%` higher than `SMF` `7.36` min). The tuned GBT beats both no-change and the lane-mean baseline at **all 40 of 40 hubs**, cutting `0.12` min (`AUS`) to `0.79` min (`EWR`, `JFK`, `PHL`) off the lane-mean error.

**By actual outcome (`models/error_by_bucket.csv`, `3,041,312` 2024 flights, lower-edge-inclusive `>= 15` min):**

| Actual delta delay | Flights | Share | GBT MAE | Lane-mean MAE | No-change MAE | GBT bias |
|---|---:|---:|---:|---:|---:|---:|
| Early >15 min | 651,055 | 21.4% | 14.41 | 15.60 | 22.20 | +14.40 |
| Early 5-15 min | 1,089,815 | 35.8% | 4.58 | 4.70 | 10.31 | +3.87 |
| Within 5 min | 782,469 | 25.7% | 5.42 | 4.78 | 2.61 | -4.65 |
| Late 5-15 min | 306,534 | 10.1% | 14.07 | 14.61 | 8.67 | -13.85 |
| Late >15 min (`>= 15`) | 211,439 | 7.0% | 32.16 | 35.48 | 29.48 | -32.06 |

*(Bias is prediction minus actual; negative means the model predicted too little delay.)*

- **The overall 18.8% MAE reduction comes from the 57.2% of flights (`1,740,870`) that recover more than 5 minutes in the air.** On on-time and late-worsening flights, predicting 0 has lower conditional error, though GBT still beats the lane mean in both late buckets (`32.16` vs `35.48` min in `late >15 min`).
- **Severe in-air delays remain missed.** Flights losing `>= 15` min airborne (`7.0%` inclusive; `6.4%` strictly `> 15` min) are under-predicted by `32.06` min on average (`32.16` vs `29.48` min no-change MAE), confirming the model is a normal-operations ETA adjuster rather than a severe-storm alarm.

**2024 weekday breakdown (`models/weekday_insights_2024.csv`, Spark `dayofweek`: 1=Sunday to 7=Saturday, strictly `> 15` min):**

| Weekday | Spark DOW | Flights | Share | Mean Dep | Mean Arr | Mean Delta | Late >15m | No-Change MAE | Lane-Mean MAE | GBT Takeoff MAE | GBT Arrival MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Monday | 2 | 460,241 | 15.13% | +13.59 | +7.58 | -6.00 | 6.02% | 11.939 | 10.025 | 9.634 | 9.611 |
| Tuesday | 3 | 423,991 | 13.94% | +10.73 | +4.38 | -6.35 | 6.02% | 12.285 | 10.213 | 9.808 | 9.776 |
| Wednesday | 4 | 420,414 | 13.82% | +11.06 | +5.20 | -5.86 | 6.35% | 12.046 | 10.163 | 9.805 | 9.779 |
| Thursday | 5 | 446,240 | 14.67% | +14.22 | +9.09 | -5.13 | 7.06% | 11.880 | 10.259 | 9.895 | 9.868 |
| Friday | 6 | 451,537 | 14.85% | +15.84 | +10.59 | -5.26 | 6.89% | 11.921 | 10.282 | 9.906 | 9.882 |
| Saturday | 7 | 392,118 | 12.89% | +13.37 | +6.90 | -6.47 | 6.05% | 12.355 | 10.316 | 9.833 | 9.806 |
| Sunday | 1 | 446,771 | 14.69% | +15.37 | +9.57 | -5.79 | 6.30% | 11.926 | 10.113 | 9.723 | 9.702 |

- **Midweek trough versus end-of-week peak:** Tuesday (`+4.38` min mean arrival delay) and Wednesday (`+5.20` min) are cleanest, whereas Thursday carries the highest severe airborne loss rate (`7.06%`) and Friday carries the highest mean arrival delay (`+10.59` min). GBT beats both baselines on all 7 weekdays under both arrival and takeoff weather.

**By hour and season (`models/error_by_hour.csv`, `models/monthly_insights_2024.csv`):**

- Error peaks for late-evening departures around `22:00` to `00:00` UTC (MAE `10.40` to `10.65` min) and reaches its trough around `09:00` to `10:00` UTC (`8.52` to `8.70` min).
- Weighted monthly MAE ranges from `8.75` min (October) to `10.74` min (January). October is calmest (`-1.34` min mean arrival delay, `4.18%` strictly `> 15` min loss), whereas convective storms lift July arrival delay to `+20.34` min, compress May airborne recovery to `-3.94` min, and push severe losses to `8.14%` (May) and `7.96%` (July). The largest single month-hub bias is `BOS` in February (`+5.43` min).

The dashboard's **Model Insights** tab renders the 40-hub tables and seasonality heatmap.

## 4. Pipeline benchmark

12 configurations, 4 steady-state batches each, 48 batches in total, captured on the earlier **24-hub** pipeline prior to the 40-hub expansion (`hub_count = 24` recorded explicitly in `benchmark/results/benchmark_summary.csv`). Config names read `c<cores>_sp<shuffle partitions>_r<producer rate>_mo<max offsets per trigger>`.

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

- **Best config:** `c4_sp8_r5000_mo20000` reaches **4,448 records/s** (`hub_count = 24`).
- **Batch compute time vs. end-to-end latency:** On `c4_sp8_r5000_mo20000`, Spark micro-batch compute time stays tight (`p50 = 3.5 s`, **`p95 = 3.9 s`** / `3,923 ms`), whereas end-to-end latency (**`p95 = 9.0 s`** / `8,967 ms`; `6.4` to `13.0 s` across the sweep) includes Kafka queue backlog wait time ahead of each micro-batch trigger.
- **Cores:** 4 cores vs. 2 at the same settings (`sp8`, `r5000`, `mo20000`): `4,448` vs. `3,640` rec/s, about **22% higher**.
- **Shuffle partitions:** 8 vs. 64 at 2 cores (`r5000`, `mo20000`): `3,640` vs. `3,484` rec/s, within 5% (no clear effect at `mo20000`; noisier at `mo5000` over 4 batches).
- **Producer rate:** At `1,000` rec/s every config lands near `1,200` to `1,400` rec/s, measuring arrival-rate pacing rather than pipeline saturation. Only `5,000` rec/s runs reveal a capacity ceiling.
- **Max offsets per trigger:** At `5,000` rec/s, raising `maxOffsetsPerTrigger` from `5,000` to `20,000` lifts throughput `2.0x` to `2.7x` (for example `1,335` to `3,640` rec/s at 2 cores) by amortizing per-batch Parquet commits across larger micro-batches.

## 5. Correctness tests

`pytest` collects **86 tests** across 11 files in `.github/workflows/ci.yml`, split into **76 pure-Python tests** and **10 Spark JVM integration tests**.

| Area | Tests | What it proves |
|---|---|---|
| Repeat-safe Gold writes | 3 (`test_dedupe_spark.py`, real Spark) | Duplicates inside a batch are dropped, rows already in Gold are dropped, and **replaying the same batch adds 0 rows** |
| Error analysis tables | 2 (`test_error_analysis_spark.py`, real Spark) | Per-bucket and per-hub MAE, bias, and baseline comparisons match expected aggregations |
| Live Spark processing & GBT parity | 5 (`test_live_processor_spark.py`, real Spark) | Latest `fetched_at` snapshot isolation, `icao24` deduplication, zero-traffic hub emission, multi-hour/STOP FAA severity parsing, and pure-Python `SparkGBTModel` parity within `1e-9` of PySpark `PipelineModel.transform()` |
| Live radar, FAA outage, `SparkGBTModel`, and producer | 22 (`test_live_radar_and_producer.py`) | Snapshot-anchored FAA freshness, multi-hour GDP and `STOP:EQ` range parsing, HTTP `429` `Retry-After` cooldowns, Kafka sink isolation, `120s` weather interval, pure-Python 90-tree recursive parity (`1e-12`), directional `lane_mean.parquet` lookup, `--config` forwarding, and benchmark CSV loading |
| Train/serve, tuning, and 40-hub contracts | 17 (`test_pipeline_contracts.py`) | Canonical 40-hub registry parity, local `flight_date` across UTC rollovers, `resolve_gbt_params` and `should_accept` overfitting gates, dynamic UI counts, and `spark.sql.session.timeZone=UTC` across all Spark builders |
| Config consistency | 10 (`test_config.py`) | Both configs list all 8 weather features, stream year is disjoint from train years, 40-hub YAML parity, and NOAA 2024 station coverage |
| Output isolation and reset | 9 (`test_stream_utils.py`) | Isolated benchmark output roots and atomic `--reset` path validation |
| Dashboard story helpers | 9 (`test_dashboard_helpers.py`) | Weather buckets, "so what" narrative copy, thin-lane filtering, and benchmark headlines match measured inputs |
| Model insight helpers | 6 (`test_model_insights.py`) | Feature importances sum cleanly by group, 40-hub MAE gain sorts properly, and summary copy handles edge cases |
| Benchmark & live-vs-historical parity | 3 (`test_benchmark_summary_matches_evaluation.py`, `test_live_vs_historical.py`) | Section 4 table matches `benchmark_summary.csv` and live-vs-historical summary states all caveats |

The 76 pure-Python tests run in ~2 seconds without starting a JVM. GitHub Actions runs the full 86-test suite on Ubuntu with Java 17 and PySpark 3.5.1.

## 6. Limits: what we cannot claim

Mapped explicitly to Objectives 1 to 5:

1. **Objective 1 (Commercial flights as freight proxy).** Historical records measure commercial passenger flights across 40 U.S. hubs (`config/hubs.py`). Extending these findings to dedicated night-sort air cargo fleets (`MEM`, `SDF`, `IND`, `ONT`) or highway trucking telematics is a domain proxy assumption.
2. **Objective 2 and 4 (2024 validation and hyperparameter-selection overlap).** The 5-stage coarse search (`scripts/tune_gbt.py`) selected the depth-8 GBT champion on the `2024` chronological validation set (`3,041,312` flights) rather than a third post-2024 test year. Consistent gains across Q1 to Q4 and H1/H2 (`models/temporal_stability_2024.csv`) plus a `+0.016` min excess train-to-validation gap constrain selection optimism, but blind multi-year generalization requires 2025+ data.
3. **Objective 3 (LIFR completed-flight survivor bias).** Filtering out cancelled and diverted flights (`Cancelled == 0`, `Diverted == 0`) leaves only completed legs. Under LIFR ceilings, heavy cancellations and diversions remove the worst-hit trips, causing completed-flight LIFR arrival delay (`+13.27` min) to dip slightly below IFR (`+15.48` min).
4. **Objective 3 and 4 (Modest `1.12%` average weather gain and observed arrival-hour weather).** Adding all 8 weather features cuts depth-5 GBT average MAE by `1.12%` (`0.112` min) using observed NOAA ISD arrival-hour readings (`sched_arr_hour_utc`), an upper bound over archived TAF forecasts. Re-scoring with strictly takeoff-time destination weather retains `98.9%` (`9.799` vs. `9.773` min), and weather's real leverage sits in ceiling and wind tails rather than calm VFR averages.
5. **Objective 4 (Severe-tail under-prediction).** Flights losing `>= 15` min airborne (`7.0%` in `error_by_bucket.csv`; `6.4%` strictly `> 15` min) suffer `32.16` min GBT MAE (`-32.06` min bias) versus `29.48` min for no-change. Point tree regression is a normal-operations ETA adjuster, not a severe-storm or closure alarm.
6. **Objective 5 (24-hub 4-batch benchmark scope and Kafka queue backlog).** `benchmark/results/benchmark_summary.csv` (`hub_count = 24`) measures 4 active micro-batches per config in a single sweep on the earlier 24-hub model. Differences under ~20% (such as `sp8` vs `sp64`) are within run noise, and end-to-end p95 latency (`6.4` to `13.0` s) includes Kafka queue wait time (`p95` batch compute time is `3.2` to `5.4` s). A longer 40-hub soak test remains future work.
7. **Objective 5 (Exploratory 505-flight live check).** `models/live_vs_historical.csv` captures `505` landed FlightAware flights across 11 sessions on one calm evening (Nov 5 to 6, 2026), scored by the midterm rule proxy prior to wiring pure-Python `SparkGBTModel` (`live/spark_gbt_scorer.py`). It is an exploratory sanity check, not a storm-day live accuracy benchmark.
8. **Objective 5 (Clear-sky `3/6` Hub Stress Index cap and prediction labels).** Because the additive `0` to `6` Hub Stress Index sums weather (`0` to `3`) and FAA (`0` to `3`) severity, clear-sky (`VFR`, weather `0`) nationwide equipment groundings cap at `3/6` (`Strained`) rather than `Severe` (`5` to `6`), motivating a standalone critical-outage override. Replay dashboard views show predictions unless labeled as actuals.

## 7. Reproduce

```bash
python -m pytest -v                                                              # full 86-test suite (Linux / Colab)
python -m pytest -q                                                              # 76 pure-Python tests (no JVM / Spark)
python pipeline/01_batch_train.py --config config/pipeline_config_colab.yaml --cache-dir /content/cache_40hubs
python scripts/tune_gbt.py --config config/pipeline_config_colab.yaml --cache-dir /content/cache_40hubs
python pipeline/04_error_analysis.py --config config/pipeline_config_colab.yaml  # 40-hub error tables
python scripts/compute_final_insights.py                                         # takeoff weather, monthly, corridor tables
python scripts/compute_v3_tables.py                                              # 3-way weather, weekday, 40-hub, stability, walkthrough, Nov 13 audit
python benchmark/run_benchmark.py --config config/pipeline_config_colab.yaml     # streaming benchmark
python live/eval_live_vs_historical.py                                           # live vs. 2024 table (needs data/live_recordings)
```

## 8. Exploratory live check vs. history (`models/live_vs_historical.*`)

**Question:** Do the airborne recovery patterns observed across `2018` to `2024` history appear on live flights?

`models/live_vs_historical.csv` and `models/live_vs_historical.json` archive an **exploratory** check across `505` landed FlightAware AeroAPI flights collected over 11 sessions on one calm evening (`2026-11-05T21:20:59Z` to `2026-11-06T02:18:38Z`), compared against the full 40-hub 2024 chronological validation set (`3,041,312` flights). Those archived live rows were scored by the midterm rule proxy **before** `live/aeroapi_predictor.py` was upgraded to load `models/gbt_pipeline_v1` and `models/lane_mean.parquet` directly via `live/spark_gbt_scorer.py` for all new captures.

| Model | Features | Live MAE (`505` calm-evening flights) | 2024 Val MAE (`3,041,312` flights, 40 hubs) | Live vs. No-Change | 2024 vs. No-Change |
|---|---:|---:|---:|---:|---:|
| Baseline 1: Predict 0 (No Change) | 0 | 12.19 | 12.04 | 0.0% | 0.0% |
| Baseline 2: Historical Route Mean | 1 | 9.66 | 10.19 | +20.7% | +15.4% |
| Live: Nov 5-6 proxy / 2024: Tuned Spark GBT (90 trees, depth 8) | 14 | 9.67 | 9.77 | +20.7% | +18.8% |

What this exploratory check supports (and does not support):

- **Schedule recovery appears live on a calm evening.** On this 505-flight sample, `77.2%` arrived earlier than their departure delay implied (mean `delta_delay = -8.45` min), and route-level historical adjustment cut MAE from `12.19` to `9.66` min (`+20.7%`).
- **Separate from the 2024 GBT evaluation.** Because the archived Nov 5 to 6 rows predate wiring `SparkGBTModel` and reflect a single calm evening (only `12` flights lost `> 15` min airborne), we report this check as exploratory rather than a live storm-day benchmark of the 90-tree GBT. All new AeroAPI captures now execute `models/gbt_pipeline_v1` directly in pure Python (`tests/test_live_radar_and_producer.py`).

## 8b. Nov 13, 2026 nationwide FAA grounding audit (`models/nov13_outage_summary.json`)

On November 13, 2026, a nationwide FAA telecom and equipment outage grounded traffic across U.S. airspace while `live/live_producer.py --record` was capturing live OpenSky, FAA NAS, and NWS METAR streams across all 40 hubs:

- **Pre-outage session:** `data/live_recordings/live_session_20261113T151832Z.jsonl` (`15:18:32Z` to `20:53:30Z`, `335.0` min, `17` OpenSky snapshots, `109,441` flight records, `482` FAA records, `877` weather records).
- **Outage session:** `data/live_recordings/live_session_20261113T231609Z.jsonl` (`23:16:09Z` to `23:47:09Z`, `31.0` min, `13` OpenSky snapshots, `15,050` flight records, `372` FAA records, `640` weather records).

**Measured airspace traffic drop (`100 km` Haversine radius around 40 hubs):**

| Comparison | Before (UTC) | After (UTC) | Absolute Drop | Relative Drop |
|---|---:|---:|---:|---:|
| Opening-to-opening (`<= 100 km` of 40 hubs) | 2,611 (`15:18:33Z`) | 533 (`23:16:10Z`) | -2,078 | **-79.6%** (`79.59%`) |
| Opening-to-opening (U.S. airborne total) | 5,923 (`15:18:33Z`) | 1,278 (`23:16:10Z`) | -4,645 | **-78.4%** (`78.42%`) |
| Peak-to-trough (`<= 100 km` of 40 hubs) | 3,054 (`18:58:15Z`) | 436 (`23:46:09Z`) | -2,618 | **-85.7%** (`85.72%`) |
| Opening-to-trough (`<= 100 km` of 40 hubs) | 2,611 (`15:18:33Z`) | 436 (`23:46:09Z`) | -2,175 | **-83.3%** (`83.30%`) |

**Captured outage-session FAA hub events (`live_session_20261113T231609Z.jsonl`):**

Live auditing during the outage exposed and fixed three FAA duration-parsing and severity defects (multi-hour `"X hours and Y minutes"` strings, min-max midpoint ranges on `General Arrival/Departure Delay Info`, and `STOP:EQ` reason escalation), all locked down in `tests/test_live_radar_and_producer.py` and `tests/test_live_processor_spark.py`:

| Hub | Hub Name | FAA Delay Program | Peak Reason | Peak Parsed Delay | FAA Severity | Weather (at peak) | Hub Stress (max) |
|---|---|---|---|---:|---:|---|---|
| EWR | Newark Liberty | General Arrival/Departure Delay Info | `EQ:FAA` | 188.0 min (`3h 1m` to `3h 15m`) | 3 | MVFR (sev 1) | 4/6 (`Strained`) |
| ORD | Chicago O'Hare | General Arrival/Departure Delay Info | `EQ:FAA` | 188.0 min (`3h 1m` to `3h 15m`) | 3 | VFR (sev 0) | 3/6 (`Strained`) |
| IAH | Houston | General Arrival/Departure Delay Info | `TM Initiatives:STOP:EQ` | 173.0 min (`2h 46m` to `3h`) | 3 | VFR (sev 0) | 3/6 (`Strained`) |
| SFO | San Francisco | Ground Delay Programs | `wind` | 138.0 min avg (`11h 30m` max) | 3 | VFR (sev 0) | 3/6 (`Strained`) |
| SAN | San Diego | Ground Delay Programs | `airport volume` | 34.0 min avg (`1h 21m` max) | 2 | VFR -> IFR (sev 0 -> 2) | 4/6 (`Strained`; `2/6 Watch` at opening) |
| BOS | Boston Logan | Ground Delay Programs | `airport volume` | 26.0 min avg (`1h 43m` max) | 2 | VFR (sev 0) | 2/6 (`Watch`) |

**Architectural lesson (clear-sky `3/6` stress cap):** Even while nationwide traffic fell `-79.6%` to `-85.7%` and `ORD`, `IAH`, and `SFO` carried 2-to-3-hour FAA equipment stops or wind GDPs (`FAA severity = 3`), clear `VFR` skies contributed `0` weather points, capping the additive `0` to `6` Hub Stress Index at **`3/6` (`Strained`)** instead of `Severe` (`5` to `6`). Production alert policies therefore require an explicit non-weather critical-outage override whenever FAA issues a `STOP:EQ` or multi-hour equipment grounding.

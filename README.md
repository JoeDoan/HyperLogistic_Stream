# HyperLogistics-Stream

Flight delay and weather analytics with predictive and real-time extensions across 40 U.S. hubs.

[![CI](https://github.com/JoeDoan/HyperLogistic_Stream/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/JoeDoan/HyperLogistic_Stream/actions/workflows/ci.yml)

| Field | Value |
|---|---|
| Course | COMP-SCI 5540 Principles of Big Data Management (Fall 2026) |
| Institution | School of Science and Engineering, University of Missouri-Kansas City (UMKC) |
| Instructor | Dr. Md Yusuf Sarwar Uddin |
| Authors | Tony Nguyen (`tmnc62@umsystem.edu`) and Joe Doan (`jdbc6@umsystem.edu`) |

## Contents

1. [Overview](#1-overview)
2. [Quick start](#2-quick-start)
3. [Download historical datasets](#3-download-historical-datasets)
4. [Pipeline script cheat sheet](#4-pipeline-script-cheat-sheet)
5. [Results by study objective](#5-results-by-study-objective)
6. [Repository layout](#6-repository-layout)
7. [Run tests](#7-run-tests)
8. [Troubleshoot common issues](#8-troubleshoot-common-issues)
9. [Academic integrity](#9-academic-integrity)

## 1. Overview

Middle-mile freight dispatchers and airport ramp teams decide at wheels-off whether to hold outbound linehaul trucks, reassign dock doors, or reposition tow tugs. Waiting until landing leaves hubs reacting after queues form. HyperLogistics-Stream combines historical Big Data analytics, post-takeoff en-route delay prediction ($\Delta = \text{ArrDelay} - \text{DepDelay}$), and live disruption monitoring across 40 U.S. passenger and express cargo hubs in [`config/hubs.py`](config/hubs.py).

Commercial domestic flights act as a public proxy for middle-mile freight movement because private trucking and cargo telematics are proprietary. Scheduled passenger and freight networks share the same 40 hubs, including all five express air-cargo hubs (Memphis `MEM`, Louisville `SDF`, Indianapolis `IND`, Cincinnati `CVG`, and Ontario `ONT`) plus major passenger gateways (`ATL`, `ORD`, `DFW`, `JFK`), runways, NWS weather, and FAA traffic programs.

### Three-layer study architecture

1. **Core Pillar (historical flight delay and weather analytics).** Aligns `17,425,442` completed flights (`20.5 GB`, years `2018` to `2024` excluding `2020`, `1,388` directional corridors) with `240` UTC NOAA ISD station-year weather archives across six U.S. time zones. This layer quantifies hub schedule padding, corridor asymmetry, diurnal and seasonal cascades, and destination weather regimes.
2. **Extension Layer 1 (leakage-controlled delay prediction).** Trains a 14-feature Spark MLlib `GBTRegressor` (`90` trees, depth `8`) on `14,384,130` flights (`2018` to `2023`, excluding `2020`) and evaluates chronologically on `3,041,312` flights in `2024`. The evaluation separates the arrival-hour weather upper bound (`9.774` min MAE) from a zero-look-ahead takeoff-hour destination weather check (`9.799` min MAE) and ships a pure-Python NumPy tree loader (`live/spark_gbt_scorer.py`) matching PySpark within `1e-9`.
3. **Extension Layer 2 (Kafka-to-Spark streaming and live disruption alerts).** Runs two Kafka lanes into Spark Structured Streaming and date-partitioned Snappy Parquet Medallion storage (Bronze raw JSON, Silver weather-joined and deduplicated, Gold scored ETAs and rolling 1-hour hub windows). A multi-threaded collector (`live/live_producer.py`) polls FAA NAS (`60s`), NWS METAR (`120s`), OpenSky radar (`120s`), and FlightAware AeroAPI (`600s`) with `HTTP 429` isolation. FastAPI (`api/main.py`) and a three-tab Streamlit dashboard (`dashboard/app.py`) serve Live Radar, Replay & Benchmark, and Model Insights.

### Operational impact

- **Cross-dock truck hold-or-release timing.** Across `3,041,312` flights in `2024`, `57.2%` recover more than `5` minutes in the air. Updating arrival estimates at takeoff cuts MAE `18.8%` below assuming no in-air recovery (`12.042` down to `9.774` min; `9.799` min with takeoff-only destination weather) and beats historical route averages at all `40` hubs, including all five cargo hubs at `<= 9.46` min MAE.
- **Ramp, gate, and tug staffing.** Comparing live FAA delay programs and NWS `IFR` or `LIFR` ceilings against `6,373` active historical hub-hour-weekday baseline cells (`models/baseline_hub_hour_dow.parquet`) flags abnormal hub stress (`0` to `6`) before inbound banks stack up.
- **Warehouse API and outage alerts.** External warehouse and transport tools query `/api/v1/hubs/{hub_code}/congestion` and `/api/v1/flights/active`, while Live Radar catches severe shocks and clear-sky FAA groundings that point tree regression under-predicts.

Pre-trained 40-hub Spark `PipelineModel` weights (`models/gbt_pipeline_v1` and `models/rf_pipeline_v1`), route and hub lookup tables (`models/lane_mean.parquet`, `models/baseline_hub_hour_dow.parquet`), and all `2024` analytics tables ship in `models/`. Fresh clones launch the dashboard and pure-Python tests without retraining.

## 2. Quick start

To inspect the dashboard and live radar without downloading the multi-gigabyte historical archive, use the committed tables in `models/` and the sample session in `data/sample/`.

### Prerequisites

Install Python `3.10+` and start Docker Desktop. The live Spark processor runs inside Docker (`Dockerfile.live`), so you do not need a local Java or Hadoop installation.

### Run the live radar stack

1. Clone the repository and install Python packages.

```bash
git clone https://github.com/JoeDoan/HyperLogistic_Stream.git
cd HyperLogistic_Stream
pip install -r requirements.txt
```

2. To poll FlightAware AeroAPI live, copy `.env.example` to `.env` and set `AEROAPI_KEY`. Skip this step to run FAA, NWS, and OpenSky feeds without an API key.

```bash
cp .env.example .env
```

3. Start Zookeeper, Kafka, and topic initialization.

```bash
docker compose up -d
```

4. In terminal A, start the live feed producer first so Kafka topics exist before Spark subscribes. Add `--record` to save JSONL captures for offline replay.

```bash
python live/live_producer.py --record
```

5. Wait about 10 seconds, then start the containerized Spark live processor in terminal B.

```bash
docker compose --profile live up -d live-processor
```

6. Launch the Streamlit dashboard and open `http://localhost:8501`.

```bash
streamlit run dashboard/app.py
```

Check container status with `docker logs --tail 5 hyperlogistics-live-processor`. The Live Radar status badge switches from `RECORDED` to `LIVE` after the next 60-second producer cycle. Stop the live stack with `docker compose --profile live down` and press `Ctrl+C` in the producer terminal.

| Service | Address |
|---|---|
| Streamlit dashboard | http://localhost:8501 |
| FastAPI docs (when `uvicorn` runs) | http://localhost:8000/docs |
| Kafka host listener | `localhost:9094` |

To inspect the 40-hub Model Insights and recorded Live Radar without Docker, Kafka, or Spark, run `streamlit run dashboard/app.py`. To verify live feed connectivity without Kafka, run `python live/live_producer.py --dry-run --once`.

## 3. Download historical datasets

> [!IMPORTANT]
> `data/` holds `11 GB` to `20.5 GB` of raw CSV archives and is excluded from Git in `.gitignore`. Download BTS and NOAA files before running batch training, Kafka historical replay, raw EDA, or full-year analytics regeneration.

```bash
# Quick 3-year local slice (~9.8 GB BTS) or full 6-year Colab corpus (2018 2019 2021 2022 2023 2024, ~18.6 GB BTS)
python scripts/download_bts.py --years 2022 2023 2024 --extract

# Hourly NOAA ISD weather across all 40 hubs (~911 MB for 3 years; 240 files / ~1.9 GB for 6 years)
python scripts/download_noaa.py --years 2022 2023 2024
```

- **Local laptop config (`config/pipeline_config.yaml`).** Trains on `2022`, validates on `2023`, and replays `2024` within a `4g` driver memory cap.
- **Full Colab corpus config (`config/pipeline_config_colab.yaml`).** Trains on `2018`, `2019`, `2021`, `2022`, and `2023` (`14,384,130` flights across `40` hubs) and validates chronologically on `2024` (`3,041,312` flights, `1,388` corridors).

## 4. Pipeline script cheat sheet

Run all commands from the repository root. Start Kafka (`docker compose up -d`) before steps 3 through 6 and step 9. On Windows or macOS laptops without a local Spark cluster, run Spark steps (1, 2, 4, 9, and 11) on Linux or Google Colab. Steps 12 and 13 run in pure Python without a JVM.

| Step | Command | Technical function | Real-world operational impact |
|---|---|---|---|
| 1. Batch train | `python pipeline/01_batch_train.py --config config/pipeline_config_colab.yaml` | Cleans BTS and NOAA files across 40 hubs, runs the 4-step weather ablation, fits `GBTRegressor` and `RandomForestRegressor`, and saves `models/` (`--cache-dir`, `--skip-rf`). | Refreshes corridor padding baselines (`lane_mean.parquet`) and weather split trees ahead of seasonal timetable changes. |
| 2. GBT hillclimb | `python scripts/tune_gbt.py --config config/pipeline_config_colab.yaml --cache-dir /content/cache_40hubs` | Runs a warm-JVM 5-stage search over tree depth, leaf floor, subsampling, and step size on `2024` with overfitting gates. | Lowers validation MAE from `9.940` to `9.774` min across `1,388` corridors while keeping the excess train-to-val gap to `+0.016` min. |
| 3. Replay producer | `python pipeline/02_kafka_producer.py --rate 1000` | Streams `2024` trips in `WheelsOff` order into Kafka topic `flights_stream` keyed by destination hub (`--limit`, `--loop`). | Simulates steady traffic (`1k` rec/s) or arrival bank surges (`5k` to `20k` rec/s) to test downstream consumers. |
| 4. Replay processor | `python pipeline/03_stream_processor.py` | Broadcast-joins NOAA weather and `lane_mean.parquet`, scores the 14-feature GBT, deduplicates in `foreachBatch`, and writes Bronze, Silver, and Gold Parquet (`--reset`, `--test`). | Publishes updated post-takeoff ETAs and 1-hour inbound hub load windows (`data/gold/hub_congestion`). |
| 5. Live producer | `python live/live_producer.py --record` | Polls FAA NAS (`60s`), NWS METAR (`120s`), OpenSky (`120s`), and AeroAPI (`600s`) with `HTTP 429` cooldowns (`--no-opensky`, `--dry-run`, `--once`). | Keeps weather and FAA disruption streams flowing to dispatch rooms even when one external API throttles. |
| 6. Live processor | `docker compose --profile live up -d live-processor` | Computes live hub stress (`0` to `6`), deduplicates OpenSky `icao24` pings, and joins `baseline_hub_hour_dow.parquet` without invoking GBT. On Linux or Colab, run `python pipeline/04_live_processor.py`. | Flags hubs running hotter than their historical weekday-hour norm within 60 seconds. |
| 7. Live vs. historical | `python live/eval_live_vs_historical.py` | Scores landed AeroAPI recordings in `data/live_recordings/` with `live/aeroapi_predictor.py` (`SparkGBTModel`) and writes `models/live_vs_historical.*`. | Audits live landed flights against `2024` baselines using the exact 90-tree Spark GBT in pure Python. |
| 8. REST API | `uvicorn api.main:app --port 8000` | Exposes `/`, `/api/v1/flights/active`, `/api/v1/hubs/{hub_code}/congestion`, `/api/v1/system/metrics`, and `/api/v1/benchmark/results` from Gold Parquet. | Feeds warehouse management, transport management, and alerting services over HTTP. |
| 9. Scalability benchmark | `python benchmark/run_benchmark.py --quick` | Sweeps CPU cores, shuffle partitions, Kafka rates, and `maxOffsetsPerTrigger` in isolated directories (`benchmark/analyze_results.py` renders charts). | Measures micro-batch throughput ceilings and backpressure latency before cluster sizing. |
| 10. Dashboard | `streamlit run dashboard/app.py` | Starts the three-tab Streamlit UI (Live Radar, Replay & Benchmark, and Model Insights). | Places live hub stress, route risk maps, streaming throughput, and 40-hub error diagnostics on one screen. |
| 11. Error analysis | `python pipeline/04_error_analysis.py --config config/pipeline_config_colab.yaml` | Computes `models/error_by_hub.csv`, `error_by_hour.csv`, `error_by_month_hub.csv`, and `error_by_bucket.csv` across 40 hubs. | Separates tight ETA corridors (`SMF`, `ONT`, `STL`) from congested gateways (`JFK`, `EWR`) and severe storm tails. |
| 12. Final insight tables | `python scripts/compute_final_insights.py` | Pure-Python `2024` feature pipeline writing `models/takeoff_weather_ablation.csv`, `corridor_asymmetry.csv`, and `monthly_insights_2024.csv`. | Verifies zero-look-ahead takeoff-hour weather scoring (`9.799` min MAE) and directional corridor splits. |
| 13. v3 analytics & outage audit | `python scripts/compute_v3_tables.py` | Pure-Python generator writing `weather_regime_insights.csv`, `wind_tier_insights.csv`, `weekday_insights_2024.csv`, `hub_summary_40.csv`, `temporal_stability_2024.csv`, `real_flight_walkthrough_2024.json`, and `nov13_outage_summary.json`. | Reproduces all three-way weather, temporal-stability, 40-hub, single-flight walkthrough, and Nov 13 FAA grounding tables without a JVM. |

Override the default configuration path (`config/pipeline_config.yaml`) with `--config <path>` or the `HYPERLOGISTICS_CONFIG` environment variable. To run exploratory analysis, execute `python scripts/run_eda.py` or open `notebooks/01_data_cleaning_and_eda.ipynb`.

## 5. Results by study objective

Every claim below matches committed outputs in `models/`, `benchmark/results/benchmark_summary.csv`, and [`EVALUATION.md`](EVALUATION.md). All historical metrics cover `14,384,130` training flights (`2018` to `2023`, excluding `2020`) and `3,041,312` flights in the `2024` chronological validation set across `40` U.S. hubs (`3,034,193` weather-matched flights, `99.8%`).

| Objective | Measured finding |
|---|---|
| **Objective 1.** Spatial padding and corridor asymmetry | Origin recovery spans `2.6x` across 40 hubs (`JFK` `-9.48` min vs. `SAN` `-3.67` min; `57.2%` of 2024 flights recover `> 5` min). Opposite directions on identical airport pairs diverge by up to `9.0` min (`SDF` to `BOS`), `8.2` min (`TPA` to `SFO`), `8.1` min (`SLC` to `SFO`), and `7.8` min (`DCA` to `JFK`). |
| **Objective 2.** Temporal and seasonal cascades | Across `6,373` baseline cells, arrivals climb from `-2` min early at `7:00 AM` to `> +12` min late by `10:00 PM`. Weekly delays rise from midweek troughs (`Tuesday` `+4.38` min) to end-of-week peaks (`Friday` `+10.59` min; `Thursday` `7.06%` strictly `> 15` min loss). Seasonally, `October` lands early (`-1.34` min, `4.18%` tail), while summer storms lift `July` to `+20.34` min and compress `May` recovery to `-3.94` min (`8.14%` tail). |
| **Objective 3.** Three-way destination weather impact | **Total volume.** Clear `VFR` (`88.4%` of flights) holds `86.4%` of positive arrival-delay minutes and `82.1%` of severe losses by volume, while non-VFR (`11.6%`, `351,800` flights) drives a disproportionate `17.9%` of severe losses. **Per-flight risk rate.** Poor ceilings double severe losses from `5.9%` (`VFR`) to `12.3%` (`IFR`), with `LIFR` at `11.3%` due to excluded cancellations. **Per-flight severity.** Rare gales (`>= 15 m/s`, `719` flights, `0.02%`) hit hardest (`+51.1` min arrival delay, `+6.1` min net airborne loss, `25.5%` severe losses) while adding `< 0.1%` of total delay volume. |
| **Objective 4.** Leakage-controlled delay prediction | Tuned 14-feature GBT (`90` trees, depth `8`) reaches `9.774` min MAE (`13.822` RMSE), beating no-change (`12.042` min, `18.8%` better) and lane mean (`10.193` min, `4.1%` better) at all `40` hubs. All five cargo hubs (`CVG`, `MEM`, `SDF`, `IND`, `ONT`) achieve `<= 9.46` min MAE. Fixed depth-5 weather ablation adds `1.12%` (`10.053` to `9.940` min, arrival-weather upper bound). Re-scoring the arrival-trained 90-tree GBT on takeoff-hour destination weather reaches `9.799` min MAE (`98.9%` gain retained without look-ahead; not retrained on takeoff weather; no bootstrap confidence intervals). Gains hold across H1 (`17.9%`) and H2 (`19.8%`). Severe tails (`>= 15` min lost, `7.0%`; `6.4%` strictly `> 15` min) remain under-predicted (`32.16` vs. `29.48` min no-change). |
| **Objective 5.** Streaming scalability and Nov 13 FAA grounding | Across 12 cloud configs on the `24`-hub 4-batch sweep (`hub_count=24` in `benchmark_summary.csv`), `c4_sp8_r5000_mo20000` peaks at `4,448` rec/s (`3.48` s p50 compute, `3.92` s p95 compute, `8.97` s p95 end-to-end with Kafka queue wait; `0` duplicates on replay). During the Nov 13, 2026 nationwide FAA outage, OpenSky hub traffic dropped `79.6%` at session opening (`2,611` to `533`; `85.7%` peak-to-trough `3,054` to `436`), alerts flagged `EWR`, `ORD`, `IAH`, `SFO`, `SAN`, and `BOS`, and clear `VFR` skies exposed the additive `3/6` stress ceiling. |
| **Exploratory live check.** Nov 5 to 6 FlightAware sample | Archived `505` landed flights across 11 calm-evening sessions (`77.2%` early, mean `-8.45` min) cut MAE from `12.19` to `9.67` min via the midterm rule proxy, matching route mean (`9.66` min). Those rows are exploratory rather than Spark GBT validation. All new live captures execute `models/gbt_pipeline_v1` in pure Python via `live/spark_gbt_scorer.py` (`<= 1e-9` Spark parity). |

See [`EVALUATION.md`](EVALUATION.md) for full 40-hub, ablation, tuning, temporal-stability, weather, benchmark, and limitation tables, and [`PIPELINE_SPECIFICATION.md`](PIPELINE_SPECIFICATION.md) for schema and NOAA cleaning rules.

## 6. Repository layout

```text
HyperLogistic_Stream/
├── README.md                       # Project overview, setup, commands, and headline results
├── EVALUATION.md                   # Complete 40-hub, weather, model, benchmark, and outage evaluation
├── PIPELINE_SPECIFICATION.md       # Medallion schemas, NOAA parsing, and SparkGBTModel spec
├── requirements.txt                # Python runtime dependencies
├── docker-compose.yml              # Zookeeper, Kafka, topic init, and live-processor profile
├── Dockerfile.live                 # Spark 3.5 container image for pipeline/04_live_processor.py
├── .env.example                    # Optional AEROAPI_KEY and OpenSky credential template
├── config/
│   ├── hubs.py                     # Canonical 40-hub registry (IATA, ICAO, timezone, coordinates)
│   ├── pipeline_config.yaml        # Local laptop config (1-year train, 4g driver)
│   └── pipeline_config_colab.yaml  # Full 5-year Colab config (90-tree depth-8 champion GBT)
├── pipeline/                       # 01_batch_train.py, 02_kafka_producer.py, 03_stream_processor.py,
│                                   # 04_live_processor.py, 04_error_analysis.py
├── live/                           # live_producer.py, spark_gbt_scorer.py, aeroapi_predictor.py,
│                                   # eval_live_vs_historical.py, fetch_{aeroapi,faa_nas,nws_weather,opensky}.py
├── scripts/                        # download_bts.py, download_noaa.py, tune_gbt.py, compute_final_insights.py,
│                                   # compute_v3_tables.py, run_eda.py, setup_colab.sh
├── api/main.py                     # FastAPI REST endpoints over Gold Parquet tables
├── dashboard/                      # app.py and live_radar.py (three-tab Streamlit UI)
├── benchmark/                      # run_benchmark.py, analyze_results.py, results/benchmark_summary.csv
├── models/                         # Committed 40-hub Spark GBT/RF weights, Parquet lookups, and v3 CSV/JSON tables
├── data/sample/                    # Offline recorded live session for Live Radar fallback
├── notebooks/                      # 01_data_cleaning_and_eda.ipynb
├── tests/                          # 86 pytest checks (76 pure-Python + 10 Spark JVM integration tests)
└── .github/workflows/ci.yml        # GitHub Actions CI (Ubuntu, Python 3.11, Java 17, PySpark 3.5.1)
```

Runtime outputs under `data/` (except `data/sample/`) and `checkpoints/` are ignored by `.gitignore`.

## 7. Run tests

The suite contains `86` tests across `11` files (`76` pure-Python unit and contract checks plus `10` Spark JVM integration tests covering Gold deduplication, error aggregation, live snapshot isolation, and `SparkGBTModel` parity within `1e-9`). GitHub Actions runs all `86` tests on Ubuntu with Java 17 and PySpark `3.5.1`.

```bash
# Full 86-test suite (Linux or Google Colab with Java 17 and Python <= 3.11)
pip install pytest pandas numpy pyyaml pyarrow streamlit plotly tqdm pyspark==3.5.1
python -m pytest -v

# Fast 76-test pure-Python suite on macOS or Windows without starting a JVM (~2 s)
python -m pytest --ignore=tests/test_dedupe_spark.py --ignore=tests/test_error_analysis_spark.py --ignore=tests/test_live_processor_spark.py -q
```

## 8. Troubleshoot common issues

| Symptom | Resolution |
|---|---|
| Replay tab displays synthetic demo data | `data/gold/` is empty until replay runs locally. Start Kafka, `02_kafka_producer.py`, and `03_stream_processor.py`, or inspect Live Radar and Model Insights directly. |
| Kafka connection refused | Run `docker compose up -d` and connect to `localhost:9094` from the host. |
| `docker compose up` cannot reach Docker API | Start Docker Desktop and wait for the engine to report running. |
| Kafka container exits with `NodeExists` | Clear stale ZooKeeper state with `docker compose down`, then run `docker compose up -d`. |
| `HADOOP_HOME and hadoop.home.dir are unset` on Windows | Run the live processor via `docker compose --profile live up -d live-processor`, and run batch Spark jobs on Linux or Colab. |
| Live processor fails with `UnknownTopicOrPartitionException` | Start `python live/live_producer.py` once to create topics, then restart `live-processor`. |
| Live Radar badge stays on `RECORDED` | Live Gold output is missing or older than 3 minutes. Start `live_producer.py` and `live-processor`, then wait 60 seconds. |
| OpenSky logs `HTTP 429` rate limits | Start `python live/live_producer.py --no-opensky`. FAA NAS, NWS weather, and AeroAPI continue unaffected. |
| `StreamlitInvalidWidthError` | Pass `width="stretch"` instead of `"container"` to `st.plotly_chart`. |
| Replay displays rows from an older run | Restart `pipeline/03_stream_processor.py` with `--reset`. |

## 9. Academic integrity

Developed as graduate coursework for COMP-SCI 5540 Principles of Big Data Management at the University of Missouri-Kansas City (UMKC). All code, experiments, and documentation follow UMKC academic integrity standards.

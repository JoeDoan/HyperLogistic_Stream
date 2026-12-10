# HyperLogistics-Stream

**Flight Delay and Weather Analytics with Predictive and Real-Time Extensions Across 40 U.S. Hubs**

[![CI](https://github.com/JoeDoan/HyperLogistic_Stream/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/JoeDoan/HyperLogistic_Stream/actions/workflows/ci.yml)

| | |
|---|---|
| **Course** | COMP-SCI 5540 Principles of Big Data Management (Fall 2026) |
| **Institution** | School of Science and Engineering, University of Missouri-Kansas City (UMKC) |
| **Instructor** | Dr. Md Yusuf Sarwar Uddin |
| **Authors** | Tony Nguyen (`tmnc62@umsystem.edu`) & Joe Doan (`jdbc6@umsystem.edu`) |

## Contents

1. [Project overview](#1-project-overview)
2. [Quick start](#2-quick-start)
3. [Data setup](#3-data-setup-required-for-batch-retraining-and-replay)
4. [Pipeline script cheat sheet](#4-pipeline-script-cheat-sheet)
5. [Repository structure](#5-repository-structure)
6. [Exploratory data analysis](#6-exploratory-data-analysis)
7. [Study architecture and five objectives](#7-study-architecture-and-five-objectives)
8. [Results](#8-results)
9. [Testing](#9-testing)
10. [Troubleshooting](#10-troubleshooting)
11. [License and academic integrity](#11-license-and-academic-integrity)

---

## 1. Project overview

In middle-mile freight logistics, unexpected transit delays create dock-door bottlenecks and missed outbound connections across downstream hubs. **HyperLogistics-Stream** combines historical Big Data analytics, leakage-controlled wheels-off delay prediction ($\Delta\text{delay} = \text{ArrDelay} - \text{DepDelay}$), and real-time disruption monitoring across **40 major U.S. logistics and passenger hubs**.

> Commercial flights serve as a **public proxy** for middle-mile freight movement because private cargo carriers do not publish shipment-level timestamps, while passenger belly cargo and air freighters share the same 40 hubs (including Memphis `MEM`, Louisville `SDF`, Indianapolis `IND`, Ontario `ONT`, Chicago `ORD`, and Dallas `DFW`), runways, NWS weather, and FAA traffic programs.

### Architecture

1. **Ingestion:** Apache Kafka replays 2024 historical trips in chronological `WheelsOff` order (keyed by destination hub across 8 partitions) at controlled rates (`1k`, `5k`, and `20k` events/sec). A multi-threaded **live producer** (`live/live_producer.py`) also publishes FAA NAS airport status (`60s`), NWS METAR weather (`120s`), OpenSky aircraft positions (`120s`), and FlightAware AeroAPI flights (`600s`).
2. **Storage (Medallion):** Date-partitioned Snappy Parquet tables in **Bronze** (raw Kafka events), **Silver** (UTC-normalized and weather-joined), and **Gold** (deduplicated ETA predictions, 1-hour sliding-window hub rollups, and live hub feeds).
3. **Processing and ML:** PySpark Structured Streaming runs micro-batch broadcast joins against NOAA and NWS weather plus stateless `foreachBatch` deduplication (within-batch `dropDuplicates` and `left_anti` join against existing Gold Parquet). Spark MLlib (`GBTRegressor` and `RandomForestRegressor`) trains and scores 14-feature en-route delay models, while `live/spark_gbt_scorer.py` (`SparkGBTModel`) loads the exact 90-tree Spark `PipelineModel` in pure Python for zero-JVM live AeroAPI scoring (verified within `1e-9` against PySpark in `tests/test_live_processor_spark.py`).
4. **Serving:** FastAPI REST endpoints (`api/main.py`) and a 3-tab Streamlit dashboard (**Live Radar**, **Replay & Benchmark**, and **Model Insights**).

### What is new, and how it differs

* **Core Pillar plus two layered extensions.** Historical delay and weather analytics across `17.4M` flights (`14,384,130` training flights in `2018-2023` excluding `2020`, plus `3,041,312` flights in the **2024 chronological validation set**, `20.5 GB` total with `240` NOAA archives) anchor both predictive modeling (Extension Layer 1) and Kafka-to-Spark live monitoring (Extension Layer 2).
* **Zero-look-ahead weather verification and pure-Python Spark GBT serving.** Re-scoring the frozen 90-tree champion GBT using strictly takeoff-time destination weather yields `9.80` min MAE (`9.799`), retaining `98.9%` of the arrival-weather `9.77` min gain without future look-ahead. `live/spark_gbt_scorer.py` executes the exact same 90-tree Spark binary in pure Python (`<= 1e-9` parity with PySpark; `0.000` min MAE difference across all 40 hubs on 2024 with Spark's `0.0` unseen-lane fill).
* **Ready to inspect on fresh clones.** Pre-trained 40-hub Spark `PipelineModel` weights (`models/gbt_pipeline_v1` and `models/rf_pipeline_v1`), Parquet route and hub baselines (`models/lane_mean.parquet`, `models/baseline_hub_hour_dow.parquet`), and full v3 insight tables ship in `models/`, so the dashboard and pure-Python tests run without a multi-hour retraining step.

### Real-world applications and operational impact

* **Cross-dock truck hold-or-release decisions for freight dispatchers.** When an inbound feeder flight departs `15` minutes late, assuming the delay stays constant triggers premature truck releases or idle dock crews. Across `3,041,312` flights in the 2024 chronological validation set, `57.2%` recover more than `5` minutes in the air, and the tuned 14-feature GBT cuts arrival-time MAE from `12.04` minutes ("no change") to `9.77` minutes (`18.8%` better; `9.80` min with takeoff-only destination weather, beating the historical route average at all `40` hubs).
* **Airport gate, tug, and ground-crew allocation.** Hub operations teams schedule tow tugs, de-icing pads, baggage belts, and tight `45`-minute connection banks around arrival waves. Comparing live FAA NAS delay programs and NWS `IFR`/`LIFR` weather against `6,373` historical hub-hour-weekday baseline cells highlights abnormal hub stress (`0` to `6`) before inbound aircraft stack up on the ramp.
* **Downstream warehouse, courier, and outage response.** Warehouse management systems and perishable-cargo couriers can poll FastAPI (`/api/v1/hubs/{hub_code}/congestion` and `/api/v1/flights/active`) for dynamic updates while relying on independent Live Radar outage alerts for severe tail shocks (`> 15` min lost airborne, or clear-sky nationwide FAA groundings like Nov 13, 2026).

---

## 2. Quick start

Runs the live radar and dashboard without downloading the multi-gigabyte historical archive. Pre-trained 40-hub tables and recorded live sessions are already in `models/` and `data/sample/`, and if live Kafka output is absent, the Replay tab falls back cleanly to demo data.

**Prerequisites:** Python 3.10+ and Docker Desktop (running). Spark and Java run inside Docker for the live path, so you do not need a local Java or Hadoop setup.

```bash
# 1. Clone and install Python dependencies
git clone https://github.com/JoeDoan/HyperLogistic_Stream.git
cd HyperLogistic_Stream
pip install -r requirements.txt

# 2. (Optional) copy environment template and add AEROAPI_KEY if polling FlightAware live
cp .env.example .env            # Windows: copy .env.example .env

# 3. Start Kafka (Zookeeper + broker + topic init)
docker compose up -d

# 4. Terminal A - publish live feeds to Kafka (add --record to save a session for offline replay)
#    Start this first so it creates the Kafka topics that the live processor reads.
python live/live_producer.py --record

# 5. Terminal B - run Spark live processor in Docker (wait ~10 s after step 4)
docker compose --profile live up -d live-processor

# 6. Start the dashboard
streamlit run dashboard/app.py
```

The live processor runs in Docker (`Dockerfile.live`) because Windows lacks Hadoop `winutils` and newer host PySpark builds do not match the Spark 3.5 Kafka connector. On Linux or Google Colab you can run `python pipeline/04_live_processor.py` directly.

Check container progress with `docker logs --tail 5 hyperlogistics-live-processor`. The Live Radar badge switches from `RECORDED` to `LIVE` after the next producer cycle (about one minute). Stop with `docker compose --profile live down` and `Ctrl+C` in the producer terminal.

Open **http://localhost:8501**.

| Service | URL |
|---|---|
| Dashboard | http://localhost:8501 |
| API docs (when `uvicorn` is running) | http://localhost:8000/docs |
| Kafka (host port) | `localhost:9094` |

**Dashboard only (no Kafka, Spark, or Docker):** `streamlit run dashboard/app.py` loads the committed 40-hub model insights and recorded live sessions immediately.
**Offline feed smoke check:** `python live/live_producer.py --dry-run --once`

---

## 3. Data setup (required for batch retraining and replay)

> [!IMPORTANT]
> `data/` holds `11 GB` to `20.5 GB` of raw CSV records (depending on selected years) and is **excluded from Git** via `.gitignore`. Download it before running batch training, historical Kafka replay, raw EDA, or full-year v3 table regeneration.

```bash
# BTS On-Time Flight Records (2022-2024 quick setup ~9.8 GB, or 2018 2019 2021 2022 2023 2024 full Colab corpus ~20.5 GB)
python scripts/download_bts.py --years 2022 2023 2024 --extract

# NOAA ISD hourly weather across all 40 hubs (~911 MB for 3 years; 240 station-year CSVs for 6 years) -> data/raw/noaa/
python scripts/download_noaa.py --years 2022 2023 2024
```

* **Local config (`config/pipeline_config.yaml`):** trains on `2022`, validates on `2023`, and replays `2024` within a `4g` driver budget.
* **Colab full-corpus config (`config/pipeline_config_colab.yaml`):** trains on `2018, 2019, 2021, 2022, 2023` (`14,384,130` flights across `40` hubs) and uses `2024` (`3,041,312` flights, `1,388` lanes) as the chronological validation and replay year.

---

## 4. Pipeline script cheat sheet

Run commands from the project root. Start Kafka first (`docker compose up -d`) for steps 3 through 6 and step 9. On Windows or macOS laptops without a local Spark cluster, run Spark steps (1, 2, 4, 9, and 11) on Google Colab or Linux; steps 12 and 13 run in pure Python without a JVM.

| Step | Script / Command | Technical function | Real-world operational role |
|---|---|---|---|
| 1. Batch train | `python pipeline/01_batch_train.py --config config/pipeline_config_colab.yaml` | Cleans BTS + NOAA records across 40 hubs, runs the 4-step weather ablation, fits `GBTRegressor` and `RandomForestRegressor`, and writes `models/` (`--cache-dir`, `--skip-rf`). | Refreshes route padding baselines (`lane_mean.parquet`) and weather split rules before a new scheduling season. |
| 2. GBT hillclimb | `python scripts/tune_gbt.py --config config/pipeline_config_colab.yaml --cache-dir /content/cache_40hubs` | Warm-JVM 5-stage search over tree depth, leaf floor, subsampling, and shrinkage on the 2024 chronological validation set, gated by overfitting checks. | Lowers validation MAE from `9.94` to `9.77` min across `1,388` lanes while keeping the excess train-to-val gap to `+0.016` min. |
| 3. Replay producer | `python pipeline/02_kafka_producer.py --rate 1000` | Streams 2024 flights in `WheelsOff` order into Kafka topic `flights_stream` keyed by destination hub (`--limit`, `--loop`). | Replays normal traffic (`1k` events/s) or hub bursts (`5k` to `20k` events/s) to test downstream consumers. |
| 4. Replay processor | `python pipeline/03_stream_processor.py` | Reads `flights_stream`, broadcast-joins NOAA weather and `lane_mean.parquet`, scores the 14-feature GBT, runs stateless `foreachBatch` deduplication, and writes Bronze/Silver/Gold Parquet (`--reset`, `--test`). | Updates post-takeoff arrival ETAs and rolling 1-hour inbound hub pressure (`data/gold/hub_congestion`). |
| 5. Live producer | `python live/live_producer.py --record` | Polls FAA NAS (`60s`), NWS METAR (`120s`), OpenSky radar (`120s`), and FlightAware AeroAPI (`600s`) with `HTTP 429` backoff (`--no-opensky`, `--dry-run`, `--once`). | Gives hub control rooms a fault-isolated ingestion daemon that keeps publishing weather and FAA advisories during rate limits. |
| 6. Live processor | `docker compose --profile live up -d live-processor` (Linux/Colab: `python pipeline/04_live_processor.py`) | Computes live hub stress (`0` to `6`), deduplicates OpenSky `icao24` transponders, and compares delays against `baseline_hub_hour_dow.parquet` without invoking GBT. | Flags hubs running hotter than normal for the current local weekday and hour within 60 seconds. |
| 7. Live vs. historical eval | `python live/eval_live_vs_historical.py` | Scores landed AeroAPI recordings in `data/live_recordings/` using `live/aeroapi_predictor.py` (`SparkGBTModel`) and writes `models/live_vs_historical.*`. | Audits live landed flights against 2024 baselines using the exact 90-tree Spark GBT in pure Python. |
| 8. REST API | `uvicorn api.main:app --port 8000` | Serves `/`, `/api/v1/flights/active`, `/api/v1/hubs/{hub_code}/congestion`, `/api/v1/system/metrics`, and `/api/v1/benchmark/results` from Gold Parquet tables. | Lets external warehouse management (WMS), transportation management (TMS), or alert bots query congested hubs over HTTP. |
| 9. Scalability benchmark | `python benchmark/run_benchmark.py --quick` | Sweeps CPU cores, shuffle partitions, Kafka rates, and `maxOffsetsPerTrigger` in isolated output directories (`benchmark/analyze_results.py` builds charts). | Measures micro-batch throughput and latency ceilings across compute and backpressure settings. |
| 10. Dashboard | `streamlit run dashboard/app.py` | Launches the 3-tab operational UI (**Live Radar**, **Replay & Benchmark**, and **Model Insights**). | Combines live hub stress, route risk maps, throughput curves, and 40-hub model diagnostics on one screen. |
| 11. Error analysis | `python pipeline/04_error_analysis.py --config config/pipeline_config_colab.yaml` | Writes `models/error_by_hub.csv`, `error_by_hour.csv`, `error_by_month_hub.csv`, and `error_by_bucket.csv` across all 40 hubs. | Identifies where ETA adjustments are tight (`SMF`, `ONT`, `STL`) and where extra buffer is required (`JFK`, severe storms). |
| 12. Final insight tables | `python scripts/compute_final_insights.py` | Pure-Python 2024 BTS + NOAA feature builder writing `models/takeoff_weather_ablation.csv`, `corridor_asymmetry.csv`, and `monthly_insights_2024.csv`. | Verifies zero-look-ahead takeoff-time destination weather (`9.80` min MAE) and quantifies directional corridor splits. |
| 13. v3 analytics & outage audit | `python scripts/compute_v3_tables.py` | Pure-Python builder writing `weather_regime_insights.csv`, `wind_tier_insights.csv`, `weekday_insights_2024.csv`, `hub_summary_40.csv`, `temporal_stability_2024.csv`, `real_flight_walkthrough_2024.json`, and `nov13_outage_summary.json`. | Produces all three-way weather, temporal-stability, 40-hub, real-flight walkthrough, and Nov 13 FAA grounding audit tables without starting a JVM. |

Defaults live in [`config/pipeline_config.yaml`](config/pipeline_config.yaml) and the canonical 40-hub registry lives in [`config/hubs.py`](config/hubs.py). Override the config file with `--config <path>` or `HYPERLOGISTICS_CONFIG`.

---

## 5. Repository structure

```text
HyperLogistic_Stream/
├── README.md
├── requirements.txt               # Runtime Python dependencies
├── docker-compose.yml             # Zookeeper + Kafka + topic init (+ live-processor profile)
├── Dockerfile.live                # Spark 3.5 container image for the live processor
├── .env.example                   # Environment variable template (AEROAPI_KEY, OpenSky creds)
├── config/
│   ├── hubs.py                    # Single source of truth for all 40 U.S. hubs, ICAO codes, timezones, coordinates
│   ├── pipeline_config.yaml       # Local 1-year laptop defaults (4g driver, 50-tree depth-5 GBT)
│   └── pipeline_config_colab.yaml # Full 5-year Colab config (90-tree depth-8 tuned GBT champion)
├── scripts/                       # download_bts.py, download_noaa.py, tune_gbt.py, compute_final_insights.py,
│                                  # compute_v3_tables.py, run_eda.py, build_notebook.py, setup_colab.sh
├── pipeline/
│   ├── 01_batch_train.py          # Spark MLlib training, weather ablation, and overfitting telemetry
│   ├── 02_kafka_producer.py       # Chronological 2024 Kafka replay producer (keyed by dest)
│   ├── 03_stream_processor.py     # Structured Streaming -> Bronze / Silver / Gold Parquet + foreachBatch dedupe
│   ├── 04_live_processor.py       # Live-topic Spark processor for hub stress and radar counts (no GBT)
│   └── 04_error_analysis.py       # 40-hub, hour, month, and delay-bucket error tables
├── live/                          # live_producer.py, spark_gbt_scorer.py (pure-Python SparkGBTModel),
│                                  # aeroapi_predictor.py, eval_live_vs_historical.py,
│                                  # fetch_aeroapi.py, fetch_opensky.py, fetch_faa_nas.py, fetch_nws_weather.py
├── api/main.py                    # FastAPI REST service over Gold Parquet tables
├── dashboard/                     # app.py, live_radar.py (Streamlit 3-tab operational dashboard)
├── benchmark/                     # run_benchmark.py, analyze_results.py, results/benchmark_summary.csv (hub_count=24)
├── notebooks/                     # 01_data_cleaning_and_eda.ipynb, 02_colab_pipeline.ipynb
├── models/                        # Committed 40-hub gbt_pipeline_v1, rf_pipeline_v1, lane_mean.parquet,
│                                  # baseline_hub_hour_dow.*, ablation.csv, tuning_results.csv, takeoff_weather_ablation.csv,
│                                  # temporal_stability_2024.csv, weather_regime_insights.csv, wind_tier_insights.csv,
│                                  # weekday_insights_2024.csv, hub_summary_40.csv, corridor_asymmetry.csv,
│                                  # monthly_insights_2024.csv, error_by_*.csv, real_flight_walkthrough_2024.json,
│                                  # nov13_outage_summary.json, live_vs_historical.*
├── tests/                         # 86 pytest checks (76 pure-Python + 10 Spark integration tests)
├── .github/workflows/ci.yml       # GitHub Actions CI running full 86-test suite with Spark 3.5.1 on Ubuntu
├── reports/figures/               # EDA figures
├── docs/                          # Final report & slides, Poster (48 x 36 in), Midterm, and Phase 2 design docs
├── EVALUATION.md                  # Full model, ablation, tuning, weather, 40-hub, outage, and benchmark evaluation
├── PIPELINE_SPECIFICATION.md      # Architecture, NOAA cleaning, SparkGBTModel, and schema specification
└── CS5540_HyperLogistics_Project_Summary.md
```

`data/` and `checkpoints/` are generated at runtime and ignored by Git.

---

## 6. Exploratory data analysis

```bash
python scripts/run_eda.py
jupyter notebook notebooks/01_data_cleaning_and_eda.ipynb
```

`scripts/run_eda.py` filters cancelled and diverted trips across all 40 hubs in `config/hubs.py`, converts local hub schedules to UTC, parses NOAA `WND`, `VIS`, `CIG`, and `TMP` fields, tests the stream-static weather join, and saves plots to `reports/figures/` plus a Bronze sample to `data/bronze/sample_cleaned_joined.parquet`.

---

## 7. Study architecture and five objectives

HyperLogistics-Stream is organized around one **Core Pillar** and two layered extensions across 40 U.S. hubs, matching the Final Report one-to-one:

* **Core Pillar (Historical Flight Delay and Weather Dynamics):** Foundational analysis of en-route delay ($\Delta\text{delay} = \text{ArrDelay} - \text{DepDelay}$) and hourly surface weather across `17.4M` flights (`14,384,130` training in `2018-2023` excluding `2020`, `3,041,312` chronological validation in `2024`), `40` U.S. hubs, `1,388` directional corridors, and `240` NOAA ISD station-year archives (`20.5 GB`).
  1. **Objective 1 (Spatial and Corridor Structure):** Quantify hub schedule padding and bidirectional corridor asymmetry across passenger gateways and express cargo hubs (`models/hub_summary_40.csv`, `models/corridor_asymmetry.csv`).
  2. **Objective 2 (Temporal and Seasonal Cascades):** Characterize how delays compound across local departure hours, weekdays, months, and halves of 2024 (`models/baseline_hub_hour_dow.csv`, `models/weekday_insights_2024.csv`, `models/monthly_insights_2024.csv`, `models/temporal_stability_2024.csv`).
  3. **Objective 3 (Surface Weather Regimes):** Rank destination weather impacts by separating network-wide delay volume from per-flight disruption severity (`models/weather_regime_insights.csv`, `models/wind_tier_insights.csv`).
* **Extension Layer 1 (Leakage-Controlled En-Route Delay Prediction):**
  4. **Objective 4 (Leakage-Free Delay Prediction):** Build and validate a takeoff-time 14-feature en-route delay estimator (`GBTRegressor`, 90 trees, depth 8) against baselines, including a strict zero-look-ahead takeoff-weather ablation and pure-Python serving parity (`models/training_metrics.json`, `models/ablation.csv`, `models/tuning_results.csv`, `models/takeoff_weather_ablation.csv`, `models/error_by_*.csv`).
* **Extension Layer 2 (Operational Kafka-to-Spark Streaming and Live Disruption Alerts):**
  5. **Objective 5 (Operational Streaming and Live Resilience):** Scale the Kafka-to-Spark Medallion lakehouse across cores, shuffle partitions, rates, and micro-batch caps (`benchmark/results/benchmark_summary.csv`, `hub_count=24`) and audit live disruption alerts during the Nov 13, 2026 nationwide FAA grounding (`models/nov13_outage_summary.json`, `models/live_vs_historical.*`).

---

## 8. Results

Full tables, methodology, 40-hub breakdowns, weekday and weather tables, outage audit, and limits live in [`EVALUATION.md`](EVALUATION.md). Headlines across all **40 U.S. hubs** (`14,384,130` training flights in `2018-2023` excluding `2020`; `3,041,312` flights in the **2024 chronological validation set**):

| Objective | Measured result |
|---|---|
| **Objective 1:** Spatial and corridor structure | Mean airborne recovery spans **2.6x** across 40 origin hubs (`JFK` `-9.48` min vs. `SAN` `-3.67` min; `57.2%` of 2024 flights recover `> 5` min). Opposite directions on identical airport pairs diverge by up to **9.0 min** (`SDF-BOS`), `8.2` min (`TPA-SFO`), `8.1` min (`SLC-SFO`), and `7.8` min (`DCA-JFK`). |
| **Objective 2:** Temporal and seasonal cascades | Delays compound across the day (early morning arrivals `-2` min to late evening `> +12` min), rise from midweek troughs (`Tuesday` `+4.38` min) to end-of-week peaks (`Friday` `+10.59` min, `Thursday` `7.06%` severe `> 15` min loss), and peak in summer convective months (`July` `+20.34` min arrival delay vs. `October` `-1.34` min). |
| **Objective 3:** Destination weather regimes | Across `3,034,193` weather-matched 2024 flights (`99.8%` NOAA match rate), degraded ceilings and visibility (`MVFR + IFR + LIFR`, `11.6%` of flights) drive cumulative delay volume (`17.3%` of net arrival delay, `17.9%` of severe `> 15` min losses). Rare gale winds (`>= 15 m/s`, `719` flights, `0.02%`) inflict the harshest per-flight shock (`+51.1` min arrival delay, `+6.09` min net airborne loss, `25.5%` severe loss rate). LIFR dips slightly below IFR due to completed-flight survivor bias. |
| **Objective 4:** Takeoff-time GBT accuracy, weather check, and stability | Tuned 14-feature GBT (`maxDepth=8`, `maxIter=90`, `stepSize=0.07`, `minInstancesPerNode=500`, `subsamplingRate=0.8`, selected on the 2024 chronological validation set) reaches **9.77 min MAE** (`13.82` RMSE), beating no-change (`12.04` min, **18.8% better**) and historical lane mean (`10.19` min, **4.1% better**) at **40 of 40 hubs**, with stable gains across H1 (`17.9%`) and H2 (`19.8%`) and all four quarters (`16.1%` to `21.9%`). Fixed depth-5 weather ablation adds **1.12%** (`10.05` to `9.94` min, arrival-weather upper bound). Strictly takeoff-time destination weather scores **9.80 min MAE** (`9.799`), retaining **98.9%** of arrival-weather gain. `live/spark_gbt_scorer.py` matches PySpark within `1e-9` (`tests/test_live_processor_spark.py`). Severe tail flights (`>= 15` min lost, `7.0%` in `error_by_bucket.csv`; `6.4%` strictly `> 15` min) remain under-predicted (`32.16` vs. `29.48` min no-change). |
| **Objective 5:** Streaming scalability (`hub_count=24`) and Nov 13 FAA grounding | On the 12-configuration **24-hub 4-batch** Colab sweep (`hub_count=24` in `benchmark_summary.csv`), `c4_sp8_r5000_mo20000` peaks at **4,448 records/s** with **3.48 s** median batch time (**3.92 s** p95 compute; **8.97 s** p95 end-to-end including Kafka queue backlog). Replaying a batch adds **0 duplicate rows** (`tests/test_dedupe_spark.py`). During the Nov 13, 2026 FAA grounding, OpenSky nearby traffic plunged **-79.6%** (`2,611 -> 533` opening; **-85.7%** peak-to-trough `3,054 -> 436`), while live alerts captured `ORD`, `EWR`, `IAH`, `SFO`, `SAN`, and `BOS` delays and revealed the additive `3/6` clear-sky stress cap. |
| **Exploratory live check:** Nov 5 to 6 FlightAware sample | Archived `505` landed flights across 11 sessions on one calm evening (`77.2%` recovering time, mean `-8.45` min) cut MAE from **12.19 to 9.67 min** (`20.7%` better). Those archived rows are **exploratory** (scored by the midterm rule proxy before wiring `SparkGBTModel`); all new AeroAPI captures score directly via `live/spark_gbt_scorer.py`. |

---

## 9. Testing

```bash
# Full 86-test suite on Linux or Google Colab (Java 17 + Python <= 3.11 for PySpark 3.5)
pip install pytest pandas numpy pyyaml pyarrow streamlit plotly tqdm pyspark==3.5.1
python -m pytest -v

# Fast pure-Python suite on macOS or Windows without starting a Spark JVM (~2 seconds)
python -m pytest --ignore=tests/test_dedupe_spark.py --ignore=tests/test_error_analysis_spark.py --ignore=tests/test_live_processor_spark.py -q
```

The **86-test suite** (`76` pure-Python unit and contract tests plus `10` Spark JVM integration tests) covers 40-hub registry parity, train/serve UTC timezone contracts, `--reset` path isolation, `PipelineModel` fail-fast guards, pure-Python `SparkGBTModel` parity (`<= 1e-9` against Spark MLlib), FAA multi-hour and `STOP:EQ` severity parsing, HTTP `429` producer backoff, error-analysis aggregations, and repeat-safe Gold deduplication. GitHub Actions CI runs the full suite with Java 17 and PySpark 3.5.1 on every push.

---

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| Replay tab shows "synthetic demo data" | `data/gold/` is empty because replay has not run locally. Start Kafka, `02_kafka_producer.py`, and `03_stream_processor.py`, or inspect Tab 1 (**Live Radar**) and Tab 3 (**Model Insights**), which read committed `models/` tables directly. |
| Kafka connection refused | Run `docker compose up -d` and connect to `localhost:9094` from the host. |
| `docker compose up` fails to reach Docker API | Start Docker Desktop and wait until its engine status reports running. |
| Kafka container exits with `NodeExists` | Stale ZooKeeper state after an unclean stop. Run `docker compose down` and then `docker compose up -d`. |
| `HADOOP_HOME and hadoop.home.dir are unset` (Windows) | Do not run Spark scripts directly on Windows. Use `docker compose --profile live up -d live-processor` or run batch scripts on Google Colab or Linux. |
| Live processor stops with `UnknownTopicOrPartitionException` | Kafka topics do not exist yet. Start `python live/live_producer.py` once, then restart `live-processor`. |
| Live Radar badge says `RECORDED` | Live Gold output is older than 3 minutes or not running; the tab displays the latest saved snapshot. Start `live_producer.py` and `live-processor` and wait ~60 seconds. |
| OpenSky rate-limit warnings (`HTTP 429`) | Run `live_producer.py --no-opensky`; FAA NAS, NWS weather, and AeroAPI continue unaffected. |
| `StreamlitInvalidWidthError` | Pass `width='stretch'` (not `'container'`) to `st.plotly_chart`. |
| Replay shows stale rows from a previous test | Re-run the stream processor with `--reset`. |

---

## 11. License and academic integrity

Developed as graduate coursework for COMP-SCI 5540 Principles of Big Data Management at the University of Missouri-Kansas City (UMKC). All code, experiments, and documentation follow UMKC academic integrity standards.

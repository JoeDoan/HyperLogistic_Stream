# HyperLogistics-Stream: End-to-End System Pipeline & Technical Specification

**Project:** Flight Delay and Weather Analytics with Predictive and Real-Time Extensions Across 40 U.S. Hubs  
**Course:** COMP-SCI 5540 Principles of Big Data Management, Fall 2026, UMKC  
**Authors:** Tony Nguyen (`tmnc62@umsystem.edu`) & Joe Doan (`jdbc6@umsystem.edu`)  
**Instructor:** Dr. Md Yusuf Sarwar Uddin  

---

## 1. System architecture diagram

```text
[ 1. CORE PILLAR: OFFLINE BATCH LAKEHOUSE & TRAINING (pipeline/01_batch_train.py, scripts/tune_gbt.py) ]
  BTS (2018-2023 excl. 2020; 2024 val) + 240 NOAA ISD CSVs (40 U.S. hubs, 20.5 GB)
      └──► Cleaning, IANA->UTC Alignment & Dual Hourly Weather Join (99.8% match)
           └──► 14-Feature Vector ──► Spark MLlib GBT (90 trees, depth 8) + RF (100 trees)
                ├──► models/gbt_pipeline_v1 & models/lane_mean.parquet (1,388 lanes)
                └──► models/baseline_hub_hour_dow.{parquet,csv} (6,373 active cells)
                                              │
          ┌───────────────────────────────────┴──────────────────────────────────────┐
          ▼ (Spark PipelineModel)                                                    ▼ (Pure-Python NumPy SparkGBTModel)
[ 2. DUAL INGESTION LAYER ]                                                 [ 3C. LIVE AEROAPI SCORING ]
  (A) Historical Replay (pipeline/02_kafka_producer.py)                       live/aeroapi_predictor.py
      └──► Kafka Topic: flights_stream (8 partitions, key: dest, 1k/5k/20k)   + live/spark_gbt_scorer.py
  (B) Live Multi-Source Feeds (live/live_producer.py)                         (zero-JVM, <=1e-9 parity vs Spark)
      ├── OpenSky Network (Positions)       ──► live_flights (120s)
      ├── FAA NAS Status (Delays & Stops)   ──► airport_status (60s)
      ├── NWS API (METAR Surface Weather)   ──► weather (120s)
      └── FlightAware AeroAPI (Flights)     ──► aeroapi_flights (600s)
                                              │
                                              ▼ Apache Kafka (Internal 9092 / Host 9094)
[ 3A & 3B. SPARK STRUCTURED STREAMING ENGINES ]
  (A) Replay Engine (pipeline/03_stream_processor.py) ◄── flights_stream
      Broadcast Join (NOAA Weather + lane_mean.parquet) ──► Spark MLlib .transform()
      ──► Stateless foreachBatch Dedupe (dropDuplicates + left_anti vs Gold) ──► Gold Output
  (B) Live Radar Processor (pipeline/04_live_processor.py) ◄── live_flights, airport_status, weather
      Latest-Snapshot Haversine Join (<=100 km, 40 hubs) + FAA/NWS Enrichment (no GBT) ──► Live Gold
                                              │
                                              ▼
[ 4. MEDALLION STORAGE LAYER (Snappy Parquet) ]
  ├── Bronze: data/bronze/flights_raw/ (raw Kafka payload archive + checkpoints)
  ├── Silver: data/silver/flights_enriched/ (cleaned & weather-joined flights)
  └── Gold:
      ├── Scored dynamic ETA predictions: data/gold/predictions/
      ├── 1-hour sliding-window hub congestion: data/gold/hub_congestion/
      └── Real-time live hub feeds: data/gold/live/{weather,airport_status,hub_traffic}/
                                              │
                                              ▼
[ 5. SERVING, ANALYTICS & BENCHMARKS ]
  ├── FastAPI Microservice (api/main.py) ──► /, /flights/active, /hubs/{hub}/congestion, /system/metrics, /benchmark/results
  ├── Streamlit Dashboard (dashboard/app.py, live_radar.py) ──► Live Radar | Replay & Benchmark | Model Insights
  ├── Pure-Python v3 Analytics (scripts/compute_final_insights.py, compute_v3_tables.py) ──► models/*.csv, *.json
  └── Benchmark Suite (benchmark/run_benchmark.py, analyze_results.py) ──► benchmark_summary.csv (hub_count=24)
```

---

## 2. Phase 1: Offline batch pipeline (data preparation and model training)

Implemented in [`pipeline/01_batch_train.py`](pipeline/01_batch_train.py), tuned in [`scripts/tune_gbt.py`](scripts/tune_gbt.py), sliced in [`pipeline/04_error_analysis.py`](pipeline/04_error_analysis.py), and extended with zero-JVM analytics in [`scripts/compute_final_insights.py`](scripts/compute_final_insights.py) and [`scripts/compute_v3_tables.py`](scripts/compute_v3_tables.py).

### 2.1 Raw data extraction (20.5 GB full Colab corpus; ~11 GB local 2022 to 2024 slice)

* **Canonical 40-hub registry (`config/hubs.py`):** Single source of truth mapping all **40 major U.S. logistics and passenger hubs** (IATA code, ICAO code, IANA timezone across 6 U.S. time zones, latitude, longitude, and hub display name), spanning major gateways (`ATL`, `ORD`, `DFW`, `DEN`, `LAX`, `JFK`, `EWR`, `SFO`) and dedicated freight centers (`MEM`, `SDF`, `CVG`, `IND`, `ONT`).
* **BTS Reporting Carrier On-Time Performance (`2018, 2019, 2021, 2022, 2023` training; `2024` chronological validation and replay; ~18.6 GB across 72 monthly CSVs):**
  * Filtering completed hub-to-hub legs (`Cancelled == 0`, `Diverted == 0`, both endpoints in the 40-hub registry) yields **17,425,442** flights across **1,388** directional `Origin -> Dest` lanes.
  * **Training split (`2018-2023`, excluding `2020`):** **`14,384,130`** completed flights (year `2020` is excluded due to pandemic schedule collapse).
  * **2024 chronological validation and replay split:** **`3,041,312`** completed flights (strictly out-of-time relative to all training rows and lane priors; also used to select the tuned depth-8 GBT settings from 5 coarse candidates, with temporal stability verified across Q1 to Q4 and H1/H2 in `models/temporal_stability_2024.csv`).
* **NOAA Integrated Surface Database (ISD) (`2018-2024` excluding `2020`; ~1.9 GB across `240` station-year CSVs = 6 years × 40 hubs):**
  * **Station mapping:** `config/hubs.py` supplies the explicit 40-hub ICAO list (`DEFAULT_ICAO_AIRPORTS`, e.g., `KATL`, `KJFK`, `KSFO`, `KMEM`, `KSDF`). [`scripts/download_noaa.py`](scripts/download_noaa.py) parses NOAA's `isd-history.csv`, selects active stations (`END >= 20240101`) matching each ICAO code, and downloads `{ICAO}_{USAF}{WBAN}.csv` archives from AWS S3 (`noaa-global-hourly-pds`).

### 2.2 Cleaning, UTC alignment, NOAA sentinel handling, and `WX_FILL` defaults

* **UTC session pinning:** Pin `spark.sql.session.timeZone = UTC` across batch, streaming, live, and test Spark builders (enforced in `tests/test_pipeline_contracts.py`) so timestamp truncation and UTC hour extraction are identical on Linux, macOS, and Windows.
* **Flight hygiene:** Drop cancelled and diverted trips (`Cancelled == 0`, `Diverted == 0`) and rows missing `DepDelay`, `ArrDelay`, `WheelsOff`, `CRSDepTime`, or `CRSArrTime`. Drop post-arrival delay-cause columns at ingestion to prevent label leakage.
* **Local-to-UTC timestamp alignment:** Convert local `FlightDate` + `HHMM` (`CRSDepTime`, `WheelsOff`, `CRSArrTime`, handling `2400` midnight rollovers) into UTC timestamps using airport IANA timezones from `config/hubs.py` (handling daylight saving transitions and cross-midnight UTC rollovers). Compute `DayOfWeek` (`1 = Sunday` to `7 = Saturday`) directly from local `FlightDate`. Truncate `wheels_off_utc` and `sched_arr_utc` to whole UTC hours (`wheels_off_hour_utc`, `sched_arr_hour_utc`). See `models/real_flight_walkthrough_2024.json` for a real flight walkthrough (`AS 41`, `JFK -> SFO`, `2024-12-22`, EST `UTC-5` / PST `UTC-8` with UTC midnight rollover and zero `WX_FILL` fallbacks).
* **NOAA ISD compound string parsing and sentinel cleaning (`pipeline/01_batch_train.py`, `pipeline/03_stream_processor.py`, `scripts/compute_final_insights.py`):**
  * `WND` (wind speed, comma field index `3`): values `>= 9999` treated as missing (`null`); otherwise divided by `10.0` to yield meters per second (`m/s`).
  * `VIS` (visibility, comma field index `0`): values `>= 999999` treated as missing (`null`); otherwise meters (`m`).
  * `TMP` (air temperature, leading signed integer): values with `abs >= 9999` treated as missing (`null`); otherwise divided by `10.0` to yield degrees Celsius (`°C`).
  * `CIG` (cloud ceiling, comma field index `0`): `null` or `>= 99999` mapped to `22000.0` m (clear sky / unlimited ceiling); otherwise meters (`m`).
  * Deduplicate weather rows on `(icao, utc_hour)` before broadcast left-joining.
* **Measured weather match rate and `WX_FILL` fixed nominal clear-weather defaults:**
  * Across the `3,041,312` flights in 2024, the destination hourly NOAA join achieves a measured **`99.8%` match rate (`3,034,193 / 3,041,312`)**.
  * The remaining `0.2%` (`7,119` rows) and any missing individual weather fields fall back to fixed nominal clear-weather defaults (`WX_FILL`):
    * `WindSpeed = 3.5` m/s
    * `Visibility = 9000.0` m
    * `Ceiling = 22000.0` m
    * `Temp = 15.0` °C
  * These exact defaults apply symmetrically to both `Origin*` and `Dest*` weather columns across batch training, Spark streaming replay, and pure-Python live scoring.

### 2.3 Feature engineering and formulation (14 numeric features)

* **Target label formulation:**
  $$\Delta\text{delay} = \text{ArrDelay} - \text{DepDelay}$$
  Predicting airborne delay change forces the model to learn schedule recovery and en-route weather/congestion evolution rather than echoing departure delay.
* **Dynamic ETA formulation:**
  $$\text{Predicted\_ETA} = \text{CRSArrTime} + \text{DepDelay} + \text{Predicted\_}\Delta\text{delay}$$
* **Feature vector (`FEATURE_COLS`, 14 numeric columns in exact `VectorAssembler` order):**
  1. **Schedule and departure state (5):** `DepDelay`, `Distance`, `DepHourUTC`, `ArrHourUTC`, `DayOfWeek` (from local `FlightDate`).
  2. **Historical corridor prior (1):** `LaneMeanDelay` (directional `Origin -> Dest` mean `delta_delay` computed on training years `2018-2023` only across `1,388` lanes; Spark fills unseen lanes with `0.0`).
  3. **Destination surface weather (4):** `DestWindSpeed`, `DestVisibility`, `DestTemp`, `DestCeiling` (joined at `sched_arr_hour_utc` in historical training as an arrival-weather upper bound; verified against zero-look-ahead takeoff-time destination weather at `wheels_off_hour_utc` in `models/takeoff_weather_ablation.csv`, retaining `98.9%` of total gain).
  4. **Origin surface weather at wheels-off UTC hour (4):** `OriginWindSpeed`, `OriginVisibility`, `OriginCeiling`, `OriginTemp`.

### 2.4 Offline model training, ablation, tuning, and serialization

* **Algorithms:** Spark MLlib `GBTRegressor` (primary) and `RandomForestRegressor` (100 trees, depth 5 bagging comparison).
* **Pipeline:** `VectorAssembler(handleInvalid="keep")` $\rightarrow$ `GBTRegressor` (`maxDepth=8`, `maxIter=90`, `stepSize=0.07`, `maxBins=128`, `minInstancesPerNode=500`, `subsamplingRate=0.8`, `seed=42`).
* **Evaluation on 2024 chronological validation (`3,041,312` flights across 40 hubs):**
  1. *Baseline 1 (No change, $\Delta\text{delay} = 0$):* MAE **`12.042`** min, RMSE `15.801` min.
  2. *Baseline 2 (Training-years directional lane mean, `1,388` lanes):* MAE **`10.193`** min, RMSE `14.614` min (`15.4%` better than Baseline 1).
  3. *Random Forest (100 trees, depth 5, 14 features):* MAE **`10.079`** min, RMSE `14.459` min (`16.3%` better).
  4. *Default GBT weather ablation (50 trees, depth 5, `models/ablation.csv`):* `10.053` min (no weather) $\rightarrow$ `9.940` min (full 8-feature weather, `+1.12%` upper-bound gain).
  5. *Tuned GBT champion (`iter4`, 90 trees, depth 8, `models/tuning_results.csv`):* MAE **`9.774`** min (`13.822` RMSE, **`18.8%`** better than Baseline 1; `+0.016` min excess train-to-val gap), or **`9.799`** min (`18.6%` better, retaining `98.9%` of gain) under strictly takeoff-time destination weather (`models/takeoff_weather_ablation.csv`).
* **Artifacts committed in `models/`:** Serialized `PipelineModel` directories (`gbt_pipeline_v1`, `rf_pipeline_v1`), Parquet lookups (`lane_mean.parquet`, `baseline_hub_hour_dow.parquet`), CSV/JSON evaluation artifacts (`training_metrics.json`, `ablation.csv`, `tuning_results.csv`, `takeoff_weather_ablation.csv`, `temporal_stability_2024.csv`, `weather_regime_insights.csv`, `wind_tier_insights.csv`, `weekday_insights_2024.csv`, `hub_summary_40.csv`, `corridor_asymmetry.csv`, `monthly_insights_2024.csv`, `error_by_*.csv`, `real_flight_walkthrough_2024.json`, `nov13_outage_summary.json`, `live_vs_historical.*`).

---

## 3. Phase 2: Ingestion layer (Kafka dual ingestion engine)

### 3.1 Mode A: Historical replay producer

Implemented in [`pipeline/02_kafka_producer.py`](pipeline/02_kafka_producer.py).

* **Input source:** Chronologically sorted 2024 BTS flight records across all 40 hubs (`flight_id`, `flight_date`, `tail_number`, `carrier`, `origin`, `dest`, `crs_dep_time_utc`, `wheels_off_utc`, `crs_arr_time_utc`, `dep_delay`, `distance`, `emit_epoch_ms`, `emit_ts`).
* **Replay mechanics:** Emits events in chronological `WheelsOff` order.
* **Throughput throttling:** Configurable rates (`1,000`, `5,000`, `20,000` events/sec) via monotonic interval pacing.
* **Target topic and partition key:** `flights_stream` (`8` partitions, **key: `dest`** per `pipeline/02_kafka_producer.py` line 292 so inbound flights for each destination hub co-locate on the same partition).

### 3.2 Mode B: Live multi-source feed producer

Implemented in [`live/live_producer.py`](live/live_producer.py). Coordinates four asynchronous pollers across the 40-hub registry:

1. **FAA NAS Status** ([`live/fetch_faa_nas.py`](live/fetch_faa_nas.py)): Polled every `60s` for ground stops, ground delay programs, and arrival/departure delay advisories (`airport_status` topic).
2. **NWS API METAR Weather** ([`live/fetch_nws_weather.py`](live/fetch_nws_weather.py)): Polled every `120s` (below the dashboard stale threshold, verified in `tests/test_live_radar_and_producer.py`) for wind speed/gusts, visibility, cloud ceiling, and temperature across all 40 hubs (`weather` topic).
3. **OpenSky Network** ([`live/fetch_opensky.py`](live/fetch_opensky.py)): Polled every `120s` for airborne transponder positions, altitudes, and vertical rates across U.S. airspace (`live_flights` topic), honoring HTTP `429 Retry-After` headers.
4. **FlightAware AeroAPI** ([`live/fetch_aeroapi.py`](live/fetch_aeroapi.py)): Polled every `600s` (when `AEROAPI_KEY` is configured) for scheduled, en-route, and recently arrived flights (`aeroapi_flights` topic).

* **Resilience safeguards:**
  * **Stale-data fallback and sink isolation:** Decouples HTTP fetch errors from Kafka publish errors; FAA and NWS pollers re-publish last-known rows tagged `stale=true` with `stale_age_s` so UI badges switch to `STALE` instead of clearing active advisories.
  * **Recorded sessions and sample fallback:** `--record` saves every published message to `data/live_recordings/*.jsonl`; fresh clones fall back to bundled snapshots in `data/sample/` so Live Radar renders offline.

### 3.3 Kafka broker configuration

Defined in [`docker-compose.yml`](docker-compose.yml): Confluent Kafka 7.6.1 + Zookeeper, internal broker port `kafka:9092`, external host listener `localhost:9094`, and `NUM_PARTITIONS=8`.

---

## 4. Phase 3: Three distinct serving and processing paths

HyperLogistics-Stream cleanly separates three runtime paths so batch replay, live disruption alerts, and live flight ETA scoring do not conflate responsibilities:

### 4.1 Path 1: Replay stream processor (`pipeline/03_stream_processor.py`)

* **Engine:** PySpark Structured Streaming consuming `flights_stream` with static schema enforcement (`FLIGHT_SCHEMA`, including `flight_date`).
* **Broadcast stream-static joins:** Broadcast-joins each micro-batch twice against cached 2024 NOAA ISD weather (`(dest_icao, sched_arr_hour_utc)` and `(origin_icao, wheels_off_hour_utc)`, ~1.5 MB) and once against `models/lane_mean.parquet` (< 20 KB), filling missing values with `WX_FILL` and `LaneMeanDelay = 0.0`.
* **Spark MLlib scoring and fail-fast guard:** Loads `models/gbt_pipeline_v1` (90 trees, depth 8) and executes `PipelineModel.transform()`. Fails fast if the model is missing unless `--allow-dummy-model` is explicitly passed (tagging rows with `is_fallback_prediction`).
* **Stateless `foreachBatch` deduplication:** `dedupe_batch` runs within-batch `dropDuplicates(["flight_id"])` followed by a `left_anti` join against existing Gold Parquet `flight_id` values, guaranteeing 0 duplicate rows on batch replay (`tests/test_dedupe_spark.py`) without unbounded multi-hour streaming state stores.
* **Hub arrival congestion windows:** Computes 1-hour sliding arrival pressure windows (15-minute slide) per destination hub using `high_risk_threshold_min = 15.0` (configured identically in both `pipeline_config.yaml` and `pipeline_config_colab.yaml`).
* **Execution flags:** Supports `--reset` (validated against `PROJECT_ROOT` and configured output roots), `--output-root`, `--no-dedupe`, and `--benchmark-label`.

### 4.2 Path 2: Live radar stream processor (`pipeline/04_live_processor.py`, no GBT)

* **Engine:** PySpark Structured Streaming consuming `live_flights`, `airport_status`, and `weather` concurrently **without invoking the GBT model**.
* **Latest-snapshot spatial hub attribution:** Filters each `live_flights` micro-batch to the latest `fetched_at` poll, deduplicates `icao24`, and left-joins Haversine proximity counts (`<= 100 km`) across all **40 hubs** so multi-poll batches never double-count aircraft and zero-traffic hubs emit `aircraft_nearby = 0` (`tests/test_live_processor_spark.py`).
* **Live enrichment and stress scoring:** Classifies METAR flight categories (`VFR`, `MVFR`, `IFR`, `LIFR`; weather severity `0` to `3`), parses FAA multi-hour delays, min-max ranges, ground delay programs, and `STOP:EQ` advisories (FAA severity `0` to `3`), computes the additive `0` to `6` Hub Stress Index, and joins `models/baseline_hub_hour_dow.{parquet,csv}` (`6,373` active cells) on each hub's local hour and weekday.

### 4.3 Path 3: Pure-Python live flight ETA scoring (`live/spark_gbt_scorer.py` & `live/aeroapi_predictor.py`)

* **Pure-Python `SparkGBTModel` (`live/spark_gbt_scorer.py`):** Loads the serialized Spark MLlib `VectorAssembler` input column order and `GBTRegressionModel` tree node/weight Parquet tables directly from `models/gbt_pipeline_v1` into vectorized NumPy `DecisionTreeArrays`, scoring all 90 depth-8 trees with zero JVM startup.
* **Parity verification:**
  * Matches PySpark `PipelineModel.transform()` within **`<= 1e-9`** on random, boundary-threshold, clear-sky, and storm test vectors (`tests/test_live_processor_spark.py::test_python_gbt_scorer_matches_spark_pipeline_model`).
  * Matches independent recursive tree traversal within **`<= 1e-12`** (`tests/test_live_radar_and_producer.py::test_spark_gbt_scorer_loads_90_trees_and_matches_recursive_traversal`).
  * Reproduces Spark's per-hub 2024 MAE, bias, and baseline metrics across all **40 hubs (`3,041,312` flights)** to **`0.000` min** when using Spark's `0.0` unseen-lane fill (`scripts/compute_v3_tables.py`).
* **Live AeroAPI pipeline (`live/aeroapi_predictor.py`):** Joins live FlightAware flights with latest NWS weather (`WX_FILL` fallbacks) and directional `models/lane_mean.parquet`, then runs `SparkGBTModel.predict_df()`. Archived Nov 5 to 6 exploratory rows (`models/live_vs_historical.csv`) were scored by the earlier midterm rule proxy prior to wiring `SparkGBTModel`; all new live captures run the exact 90-tree Spark GBT.

---

## 5. Phase 4: Storage layer (Parquet Medallion architecture)

Stream sinks write date-partitioned Snappy Parquet tables with checkpointing:

| Layer | Directory Path | Purpose | Update Strategy |
|---|---|---|---|
| **Bronze** | `data/bronze/flights_raw/` | Raw ingested Kafka payload dump with offset checkpointing | Append-only partitioned by `ingest_date` |
| **Silver** | `data/silver/flights_enriched/` | Cleaned flights joined with origin/destination NOAA weather and `lane_mean.parquet` | Append-only partitioned by `enrich_date` |
| **Gold Predictions** | `data/gold/predictions/` | Repeat-safe GBT ETA predictions for replayed 2024 flights | Stateless `foreachBatch` deduped append |
| **Gold Congestion** | `data/gold/hub_congestion/` | 1-hour sliding-window arrival pressure metrics per destination hub | Windowed micro-batch append |
| **Gold Live Feeds** | `data/gold/live/{weather,airport_status,hub_traffic}/` | Real-time live hub weather, FAA severity, and 100 km aircraft counts | Partitioned by `gold_date` |

---

## 6. Phase 5: Serving and observability layer

### 6.1 FastAPI REST microservice (`api/main.py`)

* `GET /`: Service status and Gold Parquet readiness summary.
* `GET /api/v1/flights/active`: Active in-flight trips with predicted `delta_delay` and dynamic ETA.
* `GET /api/v1/hubs/{hub_code}/congestion`: Inbound arrival volume and delay risk distribution for a destination hub.
* `GET /api/v1/system/metrics`: Streaming health indicators (batch duration, input rate, processing rate).
* `GET /api/v1/benchmark/results`: Summary rows from `benchmark/results/benchmark_summary.csv`.

### 6.2 Streamlit operational dashboard (`dashboard/app.py`, `dashboard/live_radar.py`)

* **Live Radar tab:** Interactive map of all 40 hubs showing FAA ground stops/GDPs, METAR weather categories, nearby OpenSky aircraft counts, `0` to `6` Hub Stress Index, `Today vs. Typical` baseline deltas, and `LIVE` / `STALE` / `RECORDED` badges.
* **Replay & Benchmark tab:** Vectorized U.S. fleet route map (Albers USA scope), hub inbound pressure charts, streaming health KPIs, and benchmark throughput/latency comparison plots.
* **Model Insights tab:** 40-hub GBT vs. baseline error tables, feature-group importances, actual-delay bucket breakdown, and month-by-hub seasonality heatmap.

---

## 7. Performance benchmark methodology and measured scope

Implemented in [`benchmark/run_benchmark.py`](benchmark/run_benchmark.py) and analyzed via [`benchmark/analyze_results.py`](benchmark/analyze_results.py).

`config/pipeline_config.yaml` defines a full $3 \times 3 \times 3 \times 3$ design space (cores `2, 4, 8`; shuffle partitions `8, 64, 200`; Kafka rates `1k, 5k, 20k` eps; `maxOffsetsPerTrigger` `5k, 20k, 100k`). The measured Colab sweep committed in `benchmark/results/benchmark_summary.csv` evaluates **12 configurations** (`cores` in `{2, 4}`, `shuffle_partitions` in `{8, 64}`, `ingestion_rate` in `{1000, 5000}`, `max_offsets` in `{5000, 20000}`), with `4` steady-state batches per configuration on the earlier **24-hub** pipeline (`hub_count = 24` recorded on every row).

| Factor | Measured Levels (`benchmark_summary.csv`) | Engineering Rationale |
|---|---|---|
| **Spark CPU Cores** | `2`, `4` | Quantifies local-mode multi-core speedup (`+22%` at `4,448` vs. `3,640` rec/s). |
| **Shuffle Partitions** | `8`, `64` | Compares low-overhead micro-batch partitioning against higher task fan-out (`< 5%` spread at `mo20000`). |
| **Kafka Replay Rate** | `1,000`, `5,000` eps | Separates arrival-rate pacing (`1k`) from pipeline capacity saturation (`5k`). |
| **Batch Cap (`maxOffsetsPerTrigger`)** | `5,000`, `20,000` | Enforces backpressure while amortizing Parquet commit overhead (`2.0x` to `2.7x` throughput gain). |

**Measured metrics (`c4_sp8_r5000_mo20000` best config, `hub_count = 24`):** Throughput `4,448` rec/s, `p50` batch duration `3,481` ms (`3.5 s`), `p95` batch duration `3,923` ms (`3.9 s`), and median `p95` end-to-end latency `8,967` ms (`9.0 s`, which includes Kafka queue backlog wait time ahead of each micro-batch trigger).

---

## 8. Technical risks and engineering safeguards

| Identified Failure Mode / Bottleneck | Root Cause | Mitigation & Engineering Safeguard |
|---|---|---|
| **1. Memory exhaustion under bursts** | Unbounded micro-batch offsets cause JVM OOM during `5k` to `20k` eps replay | Enforce `maxOffsetsPerTrigger` caps (`5k` / `20k`) and broadcast only small lookup tables (< 2 MB). |
| **2. Unbounded streaming state growth** | Stateful multi-hour streaming deduplication stores grow executor heap continuously | Use stateless `foreachBatch` deduplication (`dropDuplicates` + `left_anti` against Gold Parquet). |
| **3. External API rate limits (`HTTP 429`)** | OpenSky and public weather API rate caps drop live polls | Honor `Retry-After` cooldowns, decouple fetch errors from Kafka sinks, and re-publish cached rows tagged `stale=true`. |
| **4. Duplicate rows on replay or restart** | Re-running historical replay appends duplicate `flight_id` rows to Gold | Enforce `dedupe_batch` (verified `0` duplicate rows in `tests/test_dedupe_spark.py`) and safe `--reset` path validation. |
| **5. Timezone and train/serve skew** | Local wall-clock BTS timestamps across 6 U.S. time zones vs. UTC NOAA records | Pin `spark.sql.session.timeZone = UTC` everywhere, align via `config/hubs.py` IANA zones, and serve the exact Spark GBT in Python via `live/spark_gbt_scorer.py` (`<= 1e-9` parity). |
| **6. Clear-sky outage alert ceiling** | Additive `0` to `6` Hub Stress Index adds `0` weather points during clear-sky FAA groundings | Documented in the Nov 13, 2026 grounding audit (`models/nov13_outage_summary.json`): clear-sky equipment stops cap at `3/6` (`Strained`), motivating a standalone critical-outage override. |

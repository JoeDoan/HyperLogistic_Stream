# CS 5540 Principles of Big Data Management
## Tổng Quan Dự Án, Mục Tiêu, Yêu Cầu & Kiến Trúc Hệ Thống (Bản Đồng Bộ Final Report v3)

**Môn học:** COMP-SCI 5540 Principles of Big Data Management (Fall 2026, UMKC)  
**Giảng viên:** Dr. Md Yusuf Sarwar Uddin  
**Nhóm thực hiện:** Tony Nguyen (`tmnc62@umsystem.edu`) & Joe Doan (`jdbc6@umsystem.edu`)  
**Tên dự án:** HyperLogistics-Stream (Flight Delay and Weather Analytics with Predictive and Real-Time Extensions Across 40 U.S. Hubs)  
**Trạng thái đồng bộ:** Đã đồng bộ hoàn toàn với báo cáo tổng kết Final Report (tháng 12/2026), bộ bảng kiểm chứng `models/` trên 40 hub Mỹ, bộ kiểm thử tự động 86 bài (`76` pure-Python + `10` Spark JVM) và tệp chuẩn `benchmark/results/benchmark_summary.csv` (`hub_count=24`).

---

### 1. Tóm Tắt Dự Án & Kiến Trúc 3 Lớp (Project Summary)

* **Bối cảnh & Vấn đề:** Trong vận tải chặng giữa (*middle-mile freight logistics*), các chuyến bay hoặc chặng vận chuyển bị trễ ngoài dự kiến gây ùn tắc cổng tiếp nhận (*dock doors*) và lỡ kết nối tại các trung tâm trung chuyển (*distribution hubs*).
* **Cấu trúc 1 Trụ Cột Chính + 2 Lớp Mở Rộng trên 40 Hub Mỹ (`config/hubs.py`):**
  1. **Trụ Cột Chính (*Core Pillar*, Phân tích Dữ liệu Lớn Lịch sử):** Khai phá độ biến thiên độ trễ trên không ($\Delta\text{delay} = \text{ArrDelay} - \text{DepDelay}$) kết hợp thời tiết bề mặt NOAA theo giờ trên **17,425,442 chuyến bay** (**20.5 GB**, giai đoạn `2018–2024` loại trừ `2020`, `1,388` chặng bay có hướng, **`240` tệp lưu trữ NOAA ISD**).
  2. **Lớp Mở Rộng 1 (*Extension Layer 1*, Dự báo Độ trễ Không Rò Rỉ):** Huấn luyện mô hình Spark MLlib `GBTRegressor` (90 cây, độ sâu 8, 14 đặc trưng) trên **`14,384,130`** chuyến (`2018–2023`, loại trừ `2020`) và kiểm định theo thời gian trên **`3,041,312`** chuyến năm **`2024`** (**2024 chronological validation set**).
  3. **Lớp Mở Rộng 2 (*Extension Layer 2*, Streaming Kafka-to-Spark & Cảnh báo Trực tiếp):** Kết hợp hai luồng Kafka:
     * **Historical Replay Engine (`pipeline/02_kafka_producer.py` -> `03_stream_processor.py`):** Phát lại luồng 2024 theo thứ tự `WheelsOff` vào chủ đề `flights_stream` (8 phân vùng, khóa `dest`), kết nối phát quảng bá (*broadcast join*) thời tiết NOAA và `models/lane_mean.parquet`, suy luận bằng `models/gbt_pipeline_v1`, và khử trùng lặp phi trạng thái trong `foreachBatch` (`dropDuplicates` + `left_anti` với bảng Gold Parquet, 0 bản ghi trùng lặp).
     * **Live Production Stream & Radar (`live/live_producer.py` -> `04_live_processor.py`):** Thu thập 4 nguồn thời gian thực với cơ chế chịu lỗi `HTTP 429` và cờ `stale=true`: FAA NAS (`60s`), NWS METAR (`120s`), OpenSky (`120s`), và FlightAware AeroAPI (`600s`). `04_live_processor.py` tính chỉ số áp lực hub (`0–6`), đếm máy bay trong bán kính `100 km` quanh 40 hub, và đối chiếu `Today vs. Typical` trên `6,373` ô cơ sở lịch sử (`models/baseline_hub_hour_dow.parquet`) **mà không gọi mô hình GBT**.
     * **Suy luận Chuyến bay Live không cần JVM (`live/spark_gbt_scorer.py` & `live/aeroapi_predictor.py`):** Lớp `SparkGBTModel` đọc trực tiếp mảng cây Parquet của `models/gbt_pipeline_v1` (90 cây, độ sâu 8) vào NumPy thuần Python, khớp sát Spark MLlib trong ngưỡng `<= 1e-9` (`tests/test_live_processor_spark.py`) và tái lập MAE/bias năm 2024 chính xác tới `0.000` phút trên toàn bộ 40 hub khi dùng giá trị điền `0.0` của Spark cho chặng chưa thấy (`scripts/compute_v3_tables.py`).
* **4 Tầng Kiến Trúc Big Data:**
  1. **Ingestion (Thu thập):** **Apache Kafka** (`flights_stream`, `live_flights`, `airport_status`, `weather`, `aeroapi_flights`).
  2. **Storage (Lưu trữ Medallion Snappy Parquet):** **Bronze** (`data/bronze/flights_raw`), **Silver** (`data/silver/flights_enriched`), và **Gold** (`data/gold/predictions`, `data/gold/hub_congestion`, `data/gold/live/{weather,airport_status,hub_traffic}`).
  3. **Analysis & ML (Phân tích & Máy học):** `pipeline/01_batch_train.py`, `scripts/tune_gbt.py`, `pipeline/04_error_analysis.py`, cùng bộ phân tích thuần Python `scripts/compute_final_insights.py` và `scripts/compute_v3_tables.py`.
  4. **Serving & Reporting (Phục vụ & Trực quan hóa):** **FastAPI** (`api/main.py` với 5 điểm cuối REST) và **Streamlit Dashboard** (`dashboard/app.py`, `dashboard/live_radar.py`) gồm 3 thẻ **Live Radar**, **Replay & Benchmark**, và **Model Insights**.

---

### 2. Năm Mục Tiêu Nghiên Cứu (Five Study Objectives)

Toàn bộ phần đánh giá (`EVALUATION.md`) và Báo cáo tổng kết ánh xạ 1-1 theo 5 mục tiêu sau:

1. **Mục tiêu 1 (Cấu trúc Không gian & Bất đối xứng Chặng bay, Core Pillar):** Định lượng độ đệm lịch trình (*schedule padding*) và chênh lệch hai chiều giữa các cửa ngõ hành khách và các trung tâm hàng hóa (`MEM`, `SDF`, `IND`, `ONT`, `CVG`). Độ hồi phục trung bình chênh lệch **2.6 lần** (`JFK` `-9.48` phút so với `SAN` `-3.67` phút); chênh lệch hai chiều lớn nhất đạt **9.0 phút** (`SDF–BOS`).
2. **Mục tiêu 2 (Hiệu ứng Dây chuyền Theo Giờ, Thứ & Mùa, Core Pillar):** Mô tả sự tích tụ độ trễ từ sáng sớm (`-2` phút) sang tối muộn (`> +12` phút), từ giữa tuần (`Thứ Ba` `+4.38` phút) tới cuối tuần (`Thứ Sáu` `+10.59` phút; `Thứ Năm` tỷ lệ mất `> 15` phút đạt `7.06%`), và từ tháng êm nhất (`Tháng 10` `-1.34` phút) sang đỉnh bão mùa hè (`Tháng 7` `+20.34` phút).
3. **Mục tiêu 3 (Các Chế độ Thời tiết Bề mặt, Core Pillar):** Tách biệt tác nhân gây **tổng khối lượng trễ toàn mạng** với tác nhân gây **cú sốc khắc nghiệt nhất mỗi chuyến** trên `3,034,193` chuyến khớp thời tiết (`99.8%`). Trần mây và tầm nhìn thấp (`MVFR + IFR + LIFR`, `11.6%` số chuyến) tạo ra `17.3%` tổng độ trễ ròng và `17.9%` số chuyến mất `> 15` phút trên không (nhóm `LIFR` thấp hơn nhẹ `IFR` do thiên lệch sống sót của dữ liệu chuyến bay hoàn tất khi các chuyến hủy/chuyển hướng bị lọc bỏ). Ngược lại, gió giật cấp bão (`>= 15 m/s`, chỉ `719` chuyến, `0.02%`) đẩy độ trễ đến trung bình lên **`+51.1` phút**, đảo chiều $\Delta\text{delay}$ thành **`+6.09` phút** và khiến **`25.5%`** chuyến mất trên 15 phút.
4. **Mục tiêu 4 (Dự báo Độ trễ trên Không Không Rò Rỉ, Extension Layer 1):** Mô hình GBT tinh chỉnh (`90` cây, độ sâu `8`, chọn từ 5 cấu hình trên tập kiểm định thời gian 2024) đạt **`9.77` phút MAE** (`13.82` RMSE), tốt hơn **18.8%** so với giả định không đổi (`12.04` phút) và **4.1%** so với trung bình chặng lịch sử (`10.19` phút), thắng tại **40/40 hub**, ổn định đều qua cả 4 quý và H1 (`17.9%`) / H2 (`19.8%`) năm 2024 (`+0.016` phút khoảng cách quá khớp vượt trội). Kiểm định nghiêm ngặt bằng **thời tiết điểm đến tại thời điểm cất cánh** đạt **`9.80` phút MAE** (`9.799`), giữ lại **`98.9%`** mức cải thiện không nhìn trước tương lai (bên cạnh mức tăng trung bình `1.12%` ở phép loại trừ thời tiết độ sâu 5 dùng thời tiết giờ đến làm cận trên).
5. **Mục tiêu 5 (Mở rộng Streaming & Khả năng Chịu Lỗi Trực Tiếp, Extension Layer 2):**
   * **Benchmark Streaming (phạm vi 24 hub, 4 batch/cấu hình):** Trên 12 cấu hình Colab ghi trong `benchmark/results/benchmark_summary.csv` (**`hub_count = 24`**, đo trên mô hình 24 hub trước khi mở rộng lên 40 hub), cấu hình tối ưu `c4_sp8_r5000_mo20000` đạt **`4,448` bản ghi/giây**, thời gian xử lý micro-batch `p50 = 3.48 s`, **`p95 = 3.92 s`**, và độ trễ đầu cuối **`p95 = 8.97 s`** (đã bao gồm thời gian chờ hàng đợi Kafka). Kiểm thử bền bỉ (*soak test*) dài hơn trên đủ 40 hub được ghi nhận là hướng phát triển tiếp theo.
   * **Kiểm toán Sự cố Mất Tín Hiệu FAA Toàn Quốc ngày 13/11/2026 (`models/nov13_outage_summary.json`):** OpenSky ghi nhận lượng máy bay trong bán kính `100 km` quanh 40 hub sụt **`-79.6%`** (`2,611 -> 533` so hai mốc mở phiên; **`-85.7%`** từ đỉnh `3,054` xuống đáy `436`). Hệ thống live bắt đúng lệnh hoãn/dừng tại `EWR`, `ORD`, `IAH`, `SFO`, `SAN`, `BOS`, đồng thời chỉ ra giới hạn trần **`3/6` (`Strained`)** của chỉ số áp lực cộng tuyến tính khi trời quang `VFR`.
   * **Kiểm định Live Khám phá ngày 5–6/11/2026 (`models/live_vs_historical.*`):** Mẫu lưu trữ `505` chuyến FlightAware trong 1 tối trời quang (`77.2%` hồi phục thời gian, MAE giảm từ `12.19` xuống `9.67` phút) mang tính **khám phá** vì được chấm điểm bởi bộ ước lượng quy tắc giữa kỳ trước khi đấu nối `SparkGBTModel`; toàn bộ luồng thu mới hiện chạy trực tiếp trên `models/gbt_pipeline_v1` qua `live/spark_gbt_scorer.py`.

---

### 3. Yêu Cầu Môn Học & Quy Mô Tập Dữ Liệu (Course Requirements)

* **Tỷ trọng điểm số Dự án (COMP-SCI 5540):** Proposal & Pitch (`10%`), Mid-term Presentation & Mid-report (`10% + 25%`), Final Presentation, Final Report & Live Demo (`25% + 30%`).
* **Quy mô Tập dữ liệu:** Yêu cầu tối thiểu **5 GB**; dự án sử dụng **`20.5 GB`** dữ liệu thực tế cho kho huấn luyện đầy đủ trên Colab (**BTS ~18.6 GB** cho 6 năm `2018–2024` loại trừ `2020`, kèm **`240` tệp NOAA ISD ~1.9 GB** trên 40 hub; ngoài ra `config/pipeline_config.yaml` hỗ trợ lát cắt ~11 GB `2022–2024` cho máy cá nhân).
* **Đánh giá Đa chiều & Tính Minh Bạch:** Trình bày đầy đủ điểm mạnh lẫn giới hạn (`EVALUATION.md` mục 6): mô hình hồi quy cây không phải còi báo động bão cực đoan (`32.16` vs `29.48` phút MAE trên nhóm mất `>= 15` phút), `2024` vừa là tập kiểm định thời gian vừa chọn cấu hình tinh chỉnh, benchmark streaming đo ở phạm vi `hub_count = 24` với 4 batch/cấu hình, và dữ liệu hàng không thương mại đóng vai trò đại diện công khai (*public proxy*) cho vận tải hàng hóa chặng giữa.

---

### 4. Tập Dữ Liệu & Định Hướng Đại Diện Kỹ Thuật (Dataset & Technical Proxy)

1. **Kho dữ liệu đầy đủ 40 hub (`20.5 GB`, `config/pipeline_config_colab.yaml`):**
   * **BTS Airline On-Time Performance (`2018–2024`, loại trừ `2020`, ~18.6 GB):**
     * **`2018, 2019, 2021, 2022, 2023`:** `14,384,130` chuyến bay hoàn tất phục vụ huấn luyện mô hình MLlib, tính trung bình chặng có hướng (`models/lane_mean.parquet`, `1,388` chặng), và bảng cơ sở `6,373` ô (`models/baseline_hub_hour_dow.parquet`).
     * **`2024`:** `3,041,312` chuyến bay cho kiểm định thời gian (*chronological validation*) và phát lại luồng Kafka (`flights_stream`).
   * **NOAA ISD Surface Weather Hourly (`240` tệp trạm-năm, ~1.9 GB):**
     * Ánh xạ trực tiếp 40 mã ICAO từ `config/hubs.py` qua `isd-history.csv` (`scripts/download_noaa.py`), làm sạch mã lỗi (`WND >= 9999`, `VIS >= 999999`, `|TMP| >= 9999`, `CIG >= 99999 -> 22000.0`), đạt tỷ lệ khớp **`99.8%`** (`3,034,193 / 3,041,312`) và dùng giá trị mặc định cố định trời quang `WX_FILL` (`WindSpeed=3.5`, `Visibility=9000.0`, `Ceiling=22000.0`, `Temp=15.0`) cho `0.2%` giờ thiếu.
2. **Khẳng định tính chất Proxy (Public Proxy for Middle-Mile Freight):**
   * Dữ liệu hành trình xe tải chặng giữa là tài sản bảo mật thương mại của các hãng logistics.
   * Mạng lưới 40 hub bao gồm cả các siêu trung tâm hàng hóa (`MEM` FedEx, `SDF` UPS, `IND` FedEx, `CVG` Amazon Air, `ONT` Freight Hub) lẫn cửa ngõ hành khách lớn chia sẻ cùng đường băng, múi giờ, thời tiết NWS và lệnh điều tiết FAA.

---

### 5. Lộ Trình & Hiện Trạng Thực Hiện (Roadmap & Status)

| Giai đoạn | Nội dung công việc | Hiện trạng |
|---|---|:---:|
| **Phase 1 (Core Pillar)** | Xây dựng kho dữ liệu 40 hub (`20.5 GB`, `17.4M` chuyến, `240` tệp NOAA), chuẩn hóa IANA->UTC (`99.8%` khớp), phân tích không gian, thời gian và 3 chiều thời tiết (`01_batch_train.py`, `compute_final_insights.py`, `compute_v3_tables.py`). | ✅ Hoàn thành |
| **Phase 2 (Extension 1)** | Tinh chỉnh 5 bước GBT (`scripts/tune_gbt.py`, `9.77` phút MAE, thắng `40/40` hub), kiểm định thời tiết lúc cất cánh (`9.80` phút, giữ `98.9%`), ổn định H1/H2 2024, và bộ suy luận thuần Python `live/spark_gbt_scorer.py` (`<= 1e-9` so với Spark). | ✅ Hoàn thành |
| **Phase 3 (Extension 2)** | Triển khai Kafka Replay (`key: dest`), Live Producer 4 nguồn chịu lỗi `429`, Spark Structured Streaming (`03_stream_processor.py` khử trùng lặp `foreachBatch`; `04_live_processor.py` không gọi GBT), và kiểm toán sự cố FAA ngày 13/11/2026. | ✅ Hoàn thành |
| **Phase 4 (Storage & Benchmark)** | Lưu trữ Parquet Medallion (Bronze/Silver/Gold) và benchmark 12 cấu hình Colab (`benchmark_summary.csv`, `hub_count=24`, đỉnh `4,448` rec/s, `p95` batch `3.92 s`, `p95` E2E `8.97 s`). | ✅ Hoàn thành |
| **Phase 5 (Serving & CI)** | FastAPI (`api/main.py`), Streamlit Dashboard 3 thẻ (`dashboard/app.py`, `live_radar.py`), và bộ kiểm thử CI **86 bài** (`76` pure-Python + `10` Spark JVM). | ✅ Hoàn thành |
| **Final Delivery** | Đồng bộ hoàn chỉnh Final Report v3, slide thuyết trình, poster và toàn bộ tài liệu kho mã nguồn (`README.md`, `EVALUATION.md`, `PIPELINE_SPECIFICATION.md`, tệp tóm tắt này). | ✅ Hoàn thành |

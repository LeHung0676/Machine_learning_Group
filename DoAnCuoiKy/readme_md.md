# Machine Learning – Nhóm 14

Kho lưu trữ mã nguồn, dữ liệu thực nghiệm, mô hình huấn luyện và báo cáo môn học **Máy học (Machine Learning)** của **Nhóm 14**. Toàn bộ dự án được tổ chức theo cấu trúc mô-đun hóa, đảm bảo khả năng tái lập kết quả (reproducibility) và kiểm thử tự động cho từng phần nộp bài độc lập.

---

## Mục lục

1. [Tổng quan kho lưu trữ](#1-tổng-quan-kho-lưu-trữ)
2. [Đồ án cuối kỳ (`DoAnCuoiKy/`)](#2-đồ-án-cuối-kỳ-doancuoiky)
3. [Các thử thách Kaggle (`Challege 1/` & `Challege 2/`)](#3-các-thử-thách-kaggle-challege-1--challege-2)
4. [Bài thực hành theo tuần (`Lab02/` – `Lab05/`)](#4-bài-thực-hành-theo-tuần-lab02--lab05)
5. [Cấu trúc thư mục tổng thể](#5-cấu-trúc-thư-mục-tổng-thể)
6. [Hướng dẫn cài đặt và chạy dự án](#6-hướng-dẫn-cài-đặt-và-chạy-dự-án)
7. [Danh sách thành viên & Phân công nhiệm vụ](#7-danh-sách-thành-viên--phân-công-nhiệm-vụ)

---

## 1. Tổng quan kho lưu trữ

| Thư mục | Bài toán & Bộ dữ liệu | Kỹ thuật cốt lõi | Kết quả / Trạng thái |
| :--- | :--- | :--- | :--- |
| [`DoAnCuoiKy/`](DoAnCuoiKy/) | **Đồ án cuối kỳ:** Dự đoán mức tiêu thụ điện năng thiết bị gia dụng theo chuỗi thời gian (*UCI Appliances Energy Prediction*) | Time-based split, Lag features (`lag_time`), Ablation study, HistGradientBoosting, Streamlit App | $\text{RMSE} = 58.888\text{ Wh}$, $\text{MAE} = 25.248\text{ Wh}$, $R^2 = 0.580$ (Tập Test) |
| [`Challege 1/2_HousePrices/`](Challege%201/2_HousePrices/) | **Challenge 1:** Dự đoán giá nhà (*Kaggle House Prices – Advanced Regression Techniques*) | Xử lý ngoại lai, Feature Engineering, Stacking / Blending (Lasso, ElasticNet, LightGBM, CatBoost) | **Kaggle Public:** `0.12363` (RMSLE) |
| [`Challege 2/MusicGenre/`](Challege%202/MusicGenre/) | **Challenge 2:** Phân loại đa lớp thể loại âm nhạc (11 lớp) | Chuẩn hóa đơn vị thời lượng, TF-IDF tên bài hát, Ensemble đa mô hình cây & tuyến tính | **Kaggle Public:** `0.73571` · **Private:** `0.71111` |
| `Lab02/` – `Lab05/` | **Bài thực hành tuần:** Hồi quy giá nhà, Lựa chọn đặc trưng, EDA & Các thuật toán phân lớp | Ridge/Lasso, RFE/SelectKBest, SVM, Naive Bayes, Random Forest | Đã hoàn thành & nộp báo cáo đầy đủ |

---

## 2. Đồ án cuối kỳ (`DoAnCuoiKy/`)

### 2.1. Bài toán & Dữ liệu
* **Mục tiêu:** Dự đoán lượng điện năng tiêu thụ của các thiết bị gia dụng (`Appliances`, đơn vị $\text{Wh}$) ở tần suất lấy mẫu 10 phút/lần trong vòng 4,5 tháng (19.735 bản ghi).
* **Đặc trưng đầu vào:** Nhiệt độ và độ ẩm tại 9 khu vực trong nhà (`T1`–`T9`, `RH_1`–`RH_9`), dữ liệu thời tiết từ trạm khí tượng Chievres (`T_out`, `Press_mm_hg`, `RH_out`, `Windspeed`, `Visibility`, `Tdewpoint`), tiêu thụ đèn (`lights`) và các đặc trưng thời gian/độ trễ.

### 2.2. Quy trình thực nghiệm 9 bước (`notebooks/01` – `09`)
1. **Khảo sát & Phân tích khám phá (`01_data_overview`, `02_eda`):** Phát hiện phân phối lệch phải mạnh của biến mục tiêu, đa cộng tuyến giữa các cảm biến nhiệt độ/độ ẩm (kiểm định VIF) và chu kỳ tiêu thụ theo giờ trong ngày.
2. **Tiền xử lý & Chia tập theo thời gian (`03_preprocessing`):** Chia Train / Validation / Test tuần tự theo mốc thời gian nhằm ngăn chặn tuyệt đối rò rỉ dữ liệu tương lai (data leakage).
3. **Mô hình cơ sở & Tuyến tính (`04_baseline_linear`, `06_log_target`):** Đối chiếu Baseline theo giờ với Ridge Regression, khảo sát phép biến đổi $\log(1 + y)$ cho biến mục tiêu lệch phải.
4. **Mô hình cây, Boosting & Mạng nơ-ron (`05_tree_models`, `07_gradient_boosting_mlp`):** Đánh giá hiện tượng quá khớp trên Random Forest, tinh chỉnh siêu tham số cho `HistGradientBoostingRegressor` và so sánh với `MLPRegressor`.
5. **Kỹ thuật đặc trưng trễ & Đánh giá cuối (`08_lag_features`, `09_final_evaluation`):** Bổ sung các biến trễ thời gian (`lag_time`), thực hiện nghiên cứu cắt bỏ đặc trưng (Ablation study) và kiểm chứng độ quan trọng đặc trưng bằng Permutation Importance.

### 2.3. Tóm tắt kết quả trên tập Test độc lập
* **Thiết lập A (Không sử dụng lịch sử tiêu thụ điện):** $\text{RMSE} = 87.91\text{ Wh}$, $R^2 = 0.064$ — phản ánh giới hạn tự nhiên khi chỉ dựa vào cảm biến môi trường tức thời.
* **Thiết lập B (Bổ sung đặc trưng trễ `lag_time` – Mô hình được chọn):** `HistGradientBoostingRegressor` đạt $\text{RMSE} = 58.888\text{ Wh}$, $\text{MAE} = 25.248\text{ Wh}$, $R^2 = 0.580$, giảm hơn **33% sai số RMSE** so với thiết lập không có biến trễ.
* **Đảm bảo chất lượng (QA):** Toàn bộ pipeline đã được kiểm thử tái lập qua **10 vòng chạy tự động × 9 notebook** (90/90 lượt chạy thành công) và vượt qua **15/15 unit tests** bằng `pytest`.

---

## 3. Các thử thách Kaggle (`Challege 1/` & `Challege 2/`)

Cả hai thử thách đều được xây dựng theo kiến trúc hướng đối tượng chuẩn mực (`src/preprocess`, `src/model`, `src/ensemble`, `src/evaluation`, `src/pipeline`) kèm bộ kiểm thử tự động `tests/`:

* **Challenge 1 (`Challege 1/2_HousePrices/`):** Giải quyết bài toán dự đoán giá bất động sản Ames Housing với 79 đặc trưng. Nhóm kết hợp xử lý khuyết dữ liệu theo ngữ nghĩa bất động sản, tạo đặc trưng diện tích tổng hợp, biến đổi Box-Cox/Log và tổ hợp (Ensemble) giữa các mô hình tuyến tính điều chuẩn (`Lasso`, `ElasticNet`, `KernelRidge`) với cây tăng cường (`LightGBM`, `XGBoost`, `CatBoost`), đạt **0.12363** trên bảng xếp hạng Kaggle Public.
* **Challenge 2 (`Challege 2/MusicGenre/`):** Phân loại 11 thể loại nhạc từ các đặc trưng âm học (`danceability`, `energy`, `acousticness`, `tempo`,...) kết hợp trích xuất đặc trưng văn bản từ tên bài hát/nghệ sĩ, xử lý bất nhất đơn vị thời lượng (`duration_ms`) và tối ưu trọng số Ensemble, đạt **0.73571** (Public) và **0.71111** (Private).

---

## 4. Bài thực hành theo tuần (`Lab02/` – `Lab05/`)

* **`Lab02/`:** Khám phá dữ liệu, xử lý giá trị thiếu và xây dựng mô hình hồi quy dự đoán giá nhà.
* **`Lab03/`:** Phân tích tương quan nâng cao, phát hiện điểm ngoại lai (outliers) và áp dụng kỹ thuật Stacking mô hình.
* **`Lab04/`:** Đánh giá tác động của các phương pháp lựa chọn đặc trưng (Feature Selection) lên hiệu năng ($R^2$, $\text{RMSE}$) và thời gian huấn luyện.
* **`Lab05/`:** Thực hành toàn diện quy trình EDA và các thuật toán phân lớp (SVM, Naive Bayes, Random Forest) trên nhiều bộ dữ liệu thực tế (Customer Behaviour, Diabetes, Mushrooms, Wine Quality).

---

## 5. Cấu trúc thư mục tổng thể

```text
Machine_learning_Group/
├── DoAnCuoiKy/                     # Đồ án cuối kỳ (Trọng tâm)
│   ├── app/                        # Ứng dụng web demo dự đoán bằng Streamlit (app.py)
│   ├── data/raw/                   # Dữ liệu gốc energydata_complete.csv
│   ├── docs/                       # Cơ sở lý thuyết, phát biểu bài toán & tài liệu tham khảo
│   ├── models/                     # Mô hình tối ưu đã đóng gói (best_model.joblib & metadata)
│   ├── notebooks/                  # 09 notebooks thực nghiệm chính, nhật ký chạy & test_runs
│   ├── reports/                    # 23 biểu đồ trực quan hóa (figures/) & 7 bảng số liệu (tables/)
│   ├── src/                        # Mã nguồn đóng gói (data_loader, preprocessing, features, train, predict)
│   ├── tests/                      # Bộ kiểm thử đơn vị (pytest)
│   ├── README.md                   # Tài liệu hướng dẫn chi tiết của Đồ án cuối kỳ
│   └── requirements.txt            # Danh sách thư viện phụ thuộc của Đồ án cuối kỳ
├── Challege 1/2_HousePrices/       # Dự án Kaggle House Prices (Pipeline + Tests + Reports)
├── Challege 2/MusicGenre/          # Dự án Kaggle Music Genre Classification
├── Lab02/ ... Lab05/               # Mã nguồn, dữ liệu, biểu đồ và báo cáo các bài lab tuần
└── README.md                       # Tài liệu tổng quan toàn bộ kho lưu trữ
```

---

## 6. Hướng dẫn cài đặt và chạy dự án

### 6.1. Thiết lập môi trường
Yêu cầu **Python 3.10+** trở lên. Khuyến nghị khởi tạo môi trường ảo riêng cho từng thư mục dự án:

```bash
# 1. Sao chép kho lưu trữ về máy
git clone https://github.com/LeHung0676/Machine_learning_Group.git
cd Machine_learning_Group/DoAnCuoiKy        # Hoặc chuyển sang Challege 1 / Challege 2

# 2. Tạo và kích hoạt môi trường ảo
python -m venv .venv
# Trên Windows:
.venv\Scripts\activate
# Trên macOS / Linux:
source .venv/bin/activate

# 3. Cài đặt các thư viện cần thiết
pip install -r requirements.txt
```

### 6.2. Chạy ứng dụng Demo & Kiểm thử (Đồ án cuối kỳ)
Tại thư mục `DoAnCuoiKy/`:

```bash
# Chạy toàn bộ bộ kiểm thử tự động
pytest tests/

# Khởi chạy ứng dụng web dự đoán tiêu thụ điện năng
streamlit run app/app.py
```

*(Xem thêm hướng dẫn chạy từng notebook và chi tiết cấu hình trong tệp `README.md` nằm bên trong mỗi thư mục con).*

---

## 7. Danh sách thành viên & Phân công nhiệm vụ

| STT | MSSV | Họ và tên | Vai trò | Phụ trách chính trong Đồ án cuối kỳ |
| :---: | :---: | :--- | :---: | :--- |
| 1 | `3124411116` | **Lê Long Hưng** | Nhóm trưởng | Thiết kế kiến trúc kho mã nguồn (`DoAnCuoiKy/`), xây dựng module trực quan hóa (`src/visualization.py`), tổng hợp báo cáo & điều phối tiến độ nhóm. |
| 2 | `3124411009` | **Lê Đức Anh** | Thành viên | Cấu hình hệ thống (`config.py`, `data_loader.py`), phân tích khám phá dữ liệu (`02_eda`), đánh giá mô hình cuối (`09_final_evaluation`) & kiểm thử lặp 10 vòng. |
| 3 | `3124411174` | **Tất Võ Tiến Nam** | Thành viên | Khảo sát dữ liệu (`01_data_overview`), chia tập thời gian & tiền xử lý (`split.py`, `preprocessing.py`), mô hình tuyến tính, đặc trưng trễ (`features.py`) & unit tests. |
| 4 | `3124411166` | **Phạm Anh Minh** | Thành viên | Biên soạn cơ sở lý thuyết (`docs/*.md`), huấn luyện mô hình cây/Boosting/MLP (`05`, `07`), xây dựng module dự đoán (`predict.py`) & ứng dụng demo Streamlit (`app.py`). |
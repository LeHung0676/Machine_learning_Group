# Đồ án cuối kỳ Máy học: Dự đoán điện năng tiêu thụ của thiết bị gia dụng (Appliances Energy Prediction)

Kho lưu trữ mã nguồn, dữ liệu thực nghiệm, mô hình huấn luyện và báo cáo môn học **Máy học (Machine Learning)** của **Nhóm 14**. Toàn bộ dự án được tổ chức theo cấu trúc mô-đun hóa, đảm bảo khả năng tái lập kết quả (reproducibility) và kiểm thử tự động cho từng phần nộp bài độc lập.

---

## Thông tin học phần và nhóm thực hiện

- **Trường:** Đại học Sài Gòn (SGU), Khoa Công nghệ Thông tin
- **Môn học:** Máy học (Machine Learning)
- **Giảng viên hướng dẫn:** TS. Đỗ Như Tài
- **Nhóm thực hiện:** Nhóm 14
  1. **Lê Long Hưng** (MSSV: `3124411116`), nhóm trưởng *(Thiết kế kiến trúc kho mã nguồn, module trực quan hóa, tích hợp hệ thống & tổng hợp báo cáo)*
  2. **Lê Đức Anh** (MSSV: `3124411009`) *(Cấu hình hệ thống, phân tích khám phá dữ liệu EDA, đánh giá mô hình tập Test & kiểm thử tái lập 10 vòng)*
  3. **Tất Võ Tiến Nam** (MSSV: `3124411174`) *(Khảo sát dữ liệu, chia tập thời gian, tiền xử lý, mô hình cơ sở, hồi quy tuyến tính, đặc trưng trễ & unit test)*
  4. **Phạm Anh Minh** (MSSV: `3124411166`) *(Biên soạn cơ sở lý thuyết, huấn luyện mô hình cây/Boosting/MLP, tinh chỉnh siêu tham số & ứng dụng demo Streamlit)*

---

## 1. Giới thiệu đề tài và bộ dữ liệu

### 1.1. Đồ án cuối kỳ: Dự đoán điện năng tiêu thụ thiết bị gia dụng (`DoAnCuoiKy/`)
Trong các tòa nhà dân cư, thiết bị gia dụng (tủ lạnh, máy giặt, lò vi sóng, thiết bị giải trí...) chiếm tỷ trọng đáng kể trong tổng điện năng tiêu thụ. Việc dự báo chính xác phụ tải điện ngắn hạn (trong khoảng 10 phút kế tiếp) giúp hệ thống quản lý năng lượng nhà thông minh (HEMS) tối ưu lịch vận hành thiết bị, cân bằng phụ tải (demand response) và phát hiện sớm tình trạng tiêu thụ bất thường. Nhóm sử dụng **học có giám sát (Supervised Regression)** kết hợp **kỹ thuật đặc trưng chuỗi thời gian (Time-Series & Lag Feature Engineering)** để giải quyết bài toán này.

- **Tập dữ liệu:** UCI Machine Learning Repository — *Appliances Energy Prediction* (Candanedo et al., 2017)
- **Quy mô:** **19.735 bản ghi × 29 cột**, tần suất lấy mẫu **10 phút/lần**, kéo dài liên tục 4,5 tháng từ `11/01/2016 17:00` đến `27/05/2016 18:00`.
- **Biến mục tiêu (`Target`):** `Appliances` — lượng điện năng tiêu thụ của các thiết bị gia dụng trong mỗi khoảng 10 phút (đơn vị: **Wh**).
- **Các nhóm thuộc tính đầu vào:**
  - **Cảm biến môi trường trong nhà (18 biến):** Nhiệt độ (`T1`–`T9`, đơn vị $^\circ\text{C}$) và độ ẩm tương đối (`RH_1`–`RH_9`, đơn vị $\%$) tại 9 khu vực trong nhà (bếp, phòng khách, phòng giặt, văn phòng, phòng tắm, phòng ủi, phòng ngủ...) thu thập qua mạng cảm biến không dây ZigBee.
  - **Dữ liệu khí tượng ngoài trời (6 biến):** Nhiệt độ ngoài trời (`T_out`), áp suất khí quyển (`Press_mm_hg`), độ ẩm ngoài trời (`RH_out`), tốc độ gió (`Windspeed`), tầm nhìn (`Visibility`) và điểm sương (`Tdewpoint`) từ trạm thời tiết sân bay Chièvres (Bỉ).
  - **Chiếu sáng & biến đối chứng (3 biến):** Điện năng đèn chiếu sáng (`lights`, Wh) và 2 biến ngẫu nhiên nhiễu (`rv1`, `rv2`) dùng để kiểm chứng khả năng chọn lọc đặc trưng của mô hình.
  - **Đặc trưng thời gian & lịch sử tiêu thụ (12 biến tự trích xuất):** Giây trong ngày (`nsm`), mã hóa chu kỳ giờ (`hour_sin`, `hour_cos`), thứ trong tuần (`day_of_week`), cuối tuần (`is_weekend`) và 7 biến trễ quá khứ nhân quả (`lag_10m`, `lag_20m`, `lag_30m`, `lag_60m`, `roll_mean_30m`, `roll_mean_60m`, `diff_10m`).

### 1.2. Tổng quan các nội dung khác trong kho lưu trữ

| Thư mục | Nội dung & Bộ dữ liệu | Kỹ thuật cốt lõi | Trạng thái / Kết quả |
|---|---|---|---|
| [`DoAnCuoiKy/`](DoAnCuoiKy/) | **Đồ án cuối kỳ:** Dự đoán điện năng thiết bị gia dụng (*UCI Appliances Energy Prediction*) | Time-based split, Ridge/Lasso, Random Forest, MLP, HistGradientBoosting + Lag Features | **Test $\text{RMSE} = 58.888\text{ Wh}$ · $\text{MAE} = 25.248\text{ Wh}$ · $R^2 = 0.580$** |
| [`Challege 1/2_HousePrices/`](Challege%201/2_HousePrices/) | **Challenge 1:** Dự đoán giá nhà (*Kaggle House Prices – Advanced Regression Techniques*) | Xử lý khuyết dữ liệu theo miền bất động sản, Feature Engineering, Stacking 6 mô hình | **5-fold OOF $\text{RMSE} = 0.10839$ · Kaggle Public `0.12363`** |
| [`Challege 2/MusicGenre/`](Challege%202/MusicGenre/) | **Challenge 2:** Phân loại đa lớp thể loại âm nhạc (11 lớp) | Kết hợp thuộc tính âm thanh + TF-IDF tên bài hát, chuẩn hóa thời lượng, Stacking 6 mô hình | **5-fold OOF $\text{Acc} = 0.7021$ · Kaggle Public `0.73571` · Private `0.71111`** |
| `Lab02/` – `Lab05/` | **Bài thực hành theo tuần:** Hồi quy giá nhà, Lựa chọn đặc trưng, EDA & Phân lớp | Ridge/Lasso, RFE/SelectKBest, SVM, Naive Bayes, Random Forest | Đã hoàn thành & nộp báo cáo đầy đủ |

---

## 2. Cấu trúc thư mục dự án

```text
Machine_learning_Group/
│
├── DoAnCuoiKy/                                 # ĐỒ ÁN CUỐI KỲ: DỰ ĐOÁN ĐIỆN NĂNG THIẾT BỊ GIA DỤNG
│   ├── app/                                    # Ứng dụng web demo tương tác bằng Streamlit
│   │   └── app.py                              # Giao diện dự báo phụ tải 10 phút tới & mô phỏng thông số
│   │
│   ├── data/                                   # Dữ liệu phục vụ đồ án
│   │   ├── raw/
│   │   │   └── energydata_complete.csv         # Dữ liệu gốc UCI (19.735 dòng × 29 cột, giữ nguyên gốc)
│   │   ├── processed/                          # Dữ liệu sau tiền xử lý và trích xuất đặc trưng (tự sinh)
│   │   └── README.md                           # Mô tả chi tiết ý nghĩa và đơn vị từng cột dữ liệu
│   │
│   ├── docs/                                   # Tài liệu nghiên cứu & cơ sở lý thuyết
│   │   ├── bai_toan.md                         # Phát biểu bài toán, Input/Output và 4 câu hỏi nghiên cứu RQ1–RQ4
│   │   ├── nghien_cuu_lien_quan.md             # Tổng quan nghiên cứu trước & đối chiếu bài báo Candanedo (2017)
│   │   ├── ly_thuyet_tuyen_tinh_mlp.md         # Cơ sở toán học Hồi quy tuyến tính, Ridge/Lasso, VIF và MLP
│   │   ├── ly_thuyet_mo_hinh_cay.md            # Cơ sở toán học CART, Bagging, Random Forest và Gradient Boosting
│   │   └── tai_lieu_tham_khao.md               # Danh mục tài liệu tham khảo chuẩn APA
│   │
│   ├── models/                                 # Mô hình tối ưu đã đóng gói phục vụ suy luận & demo
│   │   ├── best_model.joblib                   # Mô hình HistGradientBoostingRegressor (bộ đặc trưng lag_time)
│   │   └── best_model_info.json                # Siêu tham số tối ưu, danh sách 12 đặc trưng & chỉ số tập Test
│   │
│   ├── notebooks/                              # Chuỗi 9 notebook thực nghiệm tuần tự & nhật ký kiểm thử
│   │   ├── 01_data_overview.ipynb              # Kiểm tra kích thước, giá trị khuyết & tính liên tục chuỗi 10 phút
│   │   ├── 02_eda.ipynb                        # Phân tích phân phối lệch phải, xu hướng giờ/tuần, tương quan & VIF
│   │   ├── 03_preprocessing.ipynb              # Chia Train/Validation/Test theo thời gian (70/15/15), chống rò rỉ
│   │   ├── 04_baseline_linear.ipynb            # Baseline theo giờ, OLS, Ridge (alpha=1..100), Lasso (alpha=0.5..1)
│   │   ├── 05_tree_models.ipynb                # Random Forest mặc định vs điều chuẩn, chẩn đoán Overfitting
│   │   ├── 06_log_target.ipynb                 # Thí nghiệm biến đổi mục tiêu log1p(y): đánh đổi MAE và RMSE
│   │   ├── 07_gradient_boosting_mlp.ipynb      # Tinh chỉnh lưới 18 cấu hình HistGradientBoosting & mạng MLP
│   │   ├── 08_lag_features.ipynb               # Tạo biến trễ 10–60 phút, Persistence & nghiên cứu cắt bỏ (Ablation)
│   │   ├── 09_final_evaluation.ipynb           # Đánh giá một lần trên tập Test, phân tích trôi mùa & Permutation Importance
│   │   ├── NHAT_KY_CHAY.md                     # Nhật ký chạy kiểm thử notebook & quá trình chuẩn hóa EDA v1–v7
│   │   ├── archive/                            # Lưu trữ các phiên bản EDA trung gian (02_eda_v1 đến v4)
│   │   └── test_runs/                          # Bản lưu 10 vòng chạy kiểm thử tự động & nhật ký logs/vong00–vong10.md
│   │
│   ├── reports/                                # Hình ảnh biểu đồ & bảng số liệu gốc của đồ án
│   │   ├── figures/                            # 23 biểu đồ trực quan hóa độ phân giải cao (01_*.png – 09_*.png)
│   │   │   ├── 02_target_distribution.png      # Phân phối lệch phải của biến mục tiêu Appliances
│   │   │   ├── 02_hourly_daily_pattern.png     # Chu kỳ tiêu thụ điện theo giờ trong ngày và thứ trong tuần
│   │   │   ├── 02_correlation_vif.png          # Ma trận tương quan và kiểm định đa cộng tuyến VIF
│   │   │   ├── 03_time_split.png               # Sơ đồ phân chia Train / Validation / Test theo mốc thời gian
│   │   │   ├── 07_hgb_tuning.png               # Phân tích độ nhạy siêu tham số HistGradientBoosting
│   │   │   ├── 08_lag_ablation.png             # So sánh hiệu năng các tổ hợp đặc trưng trễ (Ablation Study)
│   │   │   ├── 09_test_comparison.png          # So sánh đối đầu Thiết lập A và Thiết lập B trên tập Test
│   │   │   ├── 09_seasonal_drift.png           # Phân tích hiện tượng trôi dạt phân phối nhiệt độ theo mùa
│   │   │   └── 09_permutation_importance.png   # Biểu đồ độ quan trọng đặc trưng Permutation Importance
│   │   └── tables/                             # 7 tệp bảng số liệu thực nghiệm (.csv & .json)
│   │       ├── 07_model_comparison.csv         # Bảng đối chiếu 5 mô hình chính trên Train / CV / Validation
│   │       ├── 07_best_hgb_params.json         # Bộ siêu tham số tối ưu của HistGradientBoostingRegressor
│   │       ├── 08_lag_comparison.csv           # So sánh hiệu năng trước và sau khi thêm đặc trưng trễ
│   │       ├── 08_ablation.csv                 # Kết quả nghiên cứu cắt bỏ đặc trưng (lag_time vs full_lag)
│   │       └── 09_test_results.csv             # Bảng kết quả đánh giá chính thức trên tập Test độc lập
│   │
│   ├── src/                                    # Mã nguồn Python chuẩn hóa theo module
│   │   ├── config.py                           # Định nghĩa đường dẫn, hằng số và cấu hình toàn cục
│   │   ├── data_loader.py                      # Nạp dữ liệu gốc, phân tích mốc thời gian và kiểm tra định dạng
│   │   ├── features.py                         # Trích xuất đặc trưng thời gian (chu kỳ) và đặc trưng trễ (lag/rolling)
│   │   ├── split.py                            # Phân chia Train / Validation / Test theo trình tự thời gian
│   │   ├── preprocessing.py                    # Pipeline chuẩn hóa StandardScaler fit duy nhất trên tập Train
│   │   ├── train.py                            # Hàm huấn luyện và tìm kiếm lưới với TimeSeriesSplit CV
│   │   ├── evaluate.py                         # Tính toán bộ chỉ số hồi quy (MAE, RMSE, R², MAPE)
│   │   ├── predict.py                          # Module suy luận dự báo độc lập 10 phút kế tiếp
│   │   └── visualization.py                    # Tiện ích chuẩn hóa định dạng và xuất biểu đồ báo cáo
│   │
│   ├── tests/                                  # Bộ kiểm thử đơn vị tự động (15 test cases với pytest)
│   │   ├── test_features.py                    # Kiểm thử tính đúng đắn của đặc trưng thời gian chu kỳ
│   │   ├── test_lag_features.py                # Kiểm thử tính nhân quả (không rò rỉ tương lai) của biến trễ
│   │   ├── test_evaluate.py                    # Kiểm thử độ chính xác các hàm tính chỉ số đánh giá
│   │   └── test_predict.py                     # Kiểm thử tính nhất quán giữa dự báo đơn lẻ và dự báo chuỗi
│   │
│   ├── requirements.txt                        # Thư viện phụ thuộc của đồ án cuối kỳ
│   └── README.md                               # Tài liệu hướng dẫn chi tiết riêng cho Đồ án cuối kỳ
│
├── Challege 1/2_HousePrices/                   # CHALLENGE 1: DỰ ĐOÁN GIÁ NHÀ (KAGGLE)
│   ├── config/ & data/ & docs/                 # Cấu hình YAML, dữ liệu train/test và ghi chú làm sạch
│   ├── notebooks/ & reports/                   # Global EDA, thực nghiệm mô hình và bảng kết quả
│   ├── src/ & tests/                           # Pipeline hướng đối tượng (OOP) và 46 unit tests
│   ├── main.py & main.ipynb                    # Điểm chạy chính tạo file nộp Kaggle
│   └── SUBMIT-summarize_report/                # File nộp submission.csv & báo cáo tóm tắt
│
├── Challege 2/MusicGenre/                      # CHALLENGE 2: PHÂN LOẠI THỂ LOẠI NHẠC (11 LỚP)
│   ├── config/ & data/ & docs/                 # Cấu hình, dữ liệu âm thanh + văn bản và ghi chú làm sạch
│   ├── notebooks/ & reports/                   # EDA, thực nghiệm và tổng hợp kết quả theo từng lớp
│   ├── src/ & tests/                           # Pipeline phân loại đa phương thức và 42 unit tests
│   ├── main.py & main.ipynb                    # Điểm chạy chính tạo file dự đoán
│   └── SUBMIT-summarize_report/                # File nộp submission.csv & tài liệu báo cáo
│
├── Lab02/ – Lab05/                             # BÀI THỰC HÀNH THEO TUẦN (EDA, FEATURE SELECTION, PHÂN LỚP)
├── Experiment_Log_Nhom14.xlsx                  # Nhật ký thực nghiệm 37 lượt chạy mô hình & biểu đồ so sánh
├── Lich_su_lam_viec_ML_Nhom14.xlsx             # Nhật ký phân công và lịch sử làm việc chia đều 4 thành viên (25%/người)
└── README.md                                   # Tài liệu tổng quan toàn bộ kho mã nguồn Nhóm 14
```

---

## 3. Quy trình thực nghiệm chuẩn của dự án

Quy trình thực hiện đồ án cuối kỳ (`DoAnCuoiKy/`) được chia thành **6 giai đoạn rõ ràng và tuần tự**, đảm bảo kiểm soát tuyệt đối rò rỉ dữ liệu (data leakage) trên chuỗi thời gian:

1. **Giai đoạn 1 — Khám phá dữ liệu & Chẩn đoán thống kê:** Chạy `notebooks/01_data_overview.ipynb` và `notebooks/02_eda.ipynb` để kiểm tra tính liên tục 10 phút của 19.735 bản ghi, phát hiện phân phối lệch phải mạnh của biến mục tiêu `Appliances` (trung bình $97.7\text{ Wh}$, trung vị $60.0\text{ Wh}$, cực đại $1080\text{ Wh}$, $\text{Skewness} = 2.14$), phân tích chu kỳ tiêu thụ theo giờ trong ngày (cao điểm 18h–20h) và kiểm định đa cộng tuyến giữa các cảm biến ($14/25$ biến có $\text{VIF} > 10$).
2. **Giai đoạn 2 — Tiền xử lý & Chia tập theo thời gian:** Chạy `notebooks/03_preprocessing.ipynb` (gọi `src/split.py` và `src/preprocessing.py`) để phân chia dữ liệu tuần tự theo mốc thời gian (**70% Train**: `13.814` mẫu, **15% Validation**: `2.960` mẫu, **15% Test**: `2.961` mẫu), tuyệt đối không xáo trộn ngẫu nhiên và chỉ `fit` bộ chuẩn hóa `StandardScaler` trên tập Train.
3. **Giai đoạn 3 — Xây dựng mốc đối chuẩn & Mô hình không lịch sử điện (Thiết lập A):** Chạy lần lượt 4 notebook:
   - `04_baseline_linear.ipynb`: Baseline trung bình tổng thể, Baseline trung bình theo giờ, hồi quy OLS, Ridge ($\alpha \in \{1, 10, 100\}$) và Lasso ($\alpha \in \{0.5, 1.0\}$).
   - `05_tree_models.ipynb`: So sánh Random Forest mặc định và Random Forest điều chuẩn (`min_samples_leaf=50`) để chẩn đoán hiện tượng quá khớp (Overfitting).
   - `06_log_target.ipynb`: Đánh giá tác động của phép biến đổi mục tiêu $\log(1 + y)$ lên sự đánh đổi giữa $\text{MAE}$ và $\text{RMSE}$.
   - `07_gradient_boosting_mlp.ipynb`: Tìm kiếm lưới 18 cấu hình `HistGradientBoostingRegressor` với `TimeSeriesSplit` (5-fold) và so sánh với mạng nơ-ron đa tầng `MLPRegressor`.
4. **Giai đoạn 4 — Kỹ thuật đặc trưng trễ & Nghiên cứu cắt bỏ (Thiết lập B):** Chạy `notebooks/08_lag_features.ipynb` (gọi `src/features.py`) để khai thác tính tự tương quan bậc 1 cao ($r = 0.753$ tại độ trễ 10 phút) thông qua 7 biến lịch sử nhân quả (`lag_10m` đến `lag_60m`, `roll_mean_30m/60m`, `diff_10m`), đối chiếu với mốc `Persistence` và thực hiện **Ablation Study** để chọn ra tổ hợp gọn nhẹ tối ưu `lag_time` (12 biến).
5. **Giai đoạn 5 — Đánh giá một lần trên tập Test & Phân tích trôi mùa:** Chạy `notebooks/09_final_evaluation.ipynb` để huấn luyện lại mô hình trên `Train + Validation`, đánh giá **duy nhất một lần** trên tập Test độc lập, phân tích hiện tượng trôi dạt phân phối nhiệt độ theo mùa, đo độ quan trọng đặc trưng (`Permutation Importance`) và lưu mô hình tối ưu ra `models/best_model.joblib`.
6. **Giai đoạn 6 — Kiểm thử tái lập & Triển khai ứng dụng Demo:** Chạy bộ 15 unit tests (`pytest tests/`), kiểm chứng độ ổn định qua 10 vòng lặp tự động liên tiếp (90/90 lượt chạy notebook thành công) và triển khai ứng dụng dự báo tương tác bằng **Streamlit** (`app/app.py`).

---

## 4. Cài đặt và chạy dự án

### Bước 1: Tạo môi trường ảo và cài đặt thư viện
Cần **Python 3.10** trở lên (khuyến nghị Python 3.11–3.13). Mở Terminal / PowerShell tại thư mục gốc và chạy:

```bash
git clone https://github.com/LeHung0676/Machine_learning_Group.git
cd Machine_learning_Group/DoAnCuoiKy

python -m venv .venv
# Windows (PowerShell / CMD):
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### Bước 2: Chạy các Notebook thực nghiệm
Mở trực tiếp từng notebook trong thư mục `DoAnCuoiKy/notebooks/` trên VS Code hoặc Jupyter và chọn **Run All** theo đúng thứ tự:
- `notebooks/01_data_overview.ipynb`
- `notebooks/02_eda.ipynb`
- `notebooks/03_preprocessing.ipynb`
- `notebooks/04_baseline_linear.ipynb`
- `notebooks/05_tree_models.ipynb`
- `notebooks/06_log_target.ipynb`
- `notebooks/07_gradient_boosting_mlp.ipynb`
- `notebooks/08_lag_features.ipynb`
- `notebooks/09_final_evaluation.ipynb`

### Bước 3: Chạy kiểm thử tự động, dự đoán CLI và Demo Streamlit
Từ thư mục `DoAnCuoiKy/`:

```bash
# Chạy toàn bộ 15 kiểm thử đơn vị tự động (pytest)
python -m pytest tests/ -v

# Chạy suy luận dự báo thử nghiệm 10 phút kế tiếp qua dòng lệnh
python -m src.predict

# Khởi chạy ứng dụng web tương tác Streamlit
streamlit run app/app.py
```

---

## 5. Kết quả thực nghiệm

### 5.1. Bảng số liệu đối chuẩn trên tập Validation (Thiết lập A — Không lịch sử điện)
Đánh giá trên tập Validation (`2.960` mẫu, giai đoạn `16/04/2016 – 07/05/2016`) khi chỉ sử dụng cảm biến nhiệt độ, độ ẩm, thời tiết và đặc trưng thời gian:

| STT | Mô hình | Cấu hình | CV RMSE (Wh) | Val MAE (Wh) | Val RMSE (Wh) | Val $R^2$ | Đánh giá & Nhận xét thực tế |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | Baseline – Trung bình tổng thể | Dự đoán hằng số `98.8 Wh` | – | 53.968 | 92.394 | -0.003 | Mốc sàn cơ bản nhất; $R^2$ âm nhẹ do dịch chuyển mức tiêu thụ. |
| 2 | Baseline – Trung bình theo giờ | `groupby('hour').mean()` | 95.252 | 48.546 | 87.230 | 0.106 | Nắm bắt được nhịp sinh hoạt ngày/đêm, giảm 5.6% RMSE. |
| 3 | Linear Regression (OLS) | `fit_intercept=True`, StandardScaler | 98.546 | 51.932 | 86.419 | 0.122 | Bị nhiễu trọng số do đa cộng tuyến mạnh giữa các cảm biến. |
| 4 | Ridge Regression | `alpha=100.0`, L2 penalty | 96.663 | 51.050 | 85.597 | 0.139 | Thu nhỏ phương sai trọng số, ổn định hơn OLS. |
| 5 | Lasso Regression | `alpha=1.0`, L1 penalty | 96.115 | 49.125 | 85.263 | 0.146 | Loại bỏ 12/37 đặc trưng dư thừa (đưa hệ số biến nhiễu `rv1` về 0). |
| 6 | Random Forest (Mặc định) | `n_estimators=200`, `max_depth=None` | 117.960 | 69.056 | 103.464 | -0.258 | **Quá khớp nghiêm trọng** (Train $R^2 = 0.947$ nhưng Val $R^2$ âm). |
| 7 | Random Forest (Điều chuẩn) | `min_samples_leaf=50`, `max_features=0.33` | **94.031** | 46.652 | 84.680 | 0.157 | Khắc phục quá khớp, đạt CV RMSE thấp nhất ở Thiết lập A. |
| 8 | MLP Regressor (16 nơ-ron) | `hidden_layer_sizes=(16,)`, `alpha=10` | 96.962 | 49.914 | 89.358 | 0.061 | Hội tụ ổn định nhưng hiệu năng kém hơn mô hình cây và Lasso. |
| 9 | **HistGradientBoosting (Tinh chỉnh)** | `lr=0.02`, `max_leaf=7`, `min_leaf=100` | 94.401 | **45.271** | **84.391** | **0.163** | **Tốt nhất ở Thiết lập A** trên Validation (giảm 3.3% RMSE so với Baseline). |

### 5.2. Bảng kết quả các mô hình trên bộ đặc trưng trễ & Nghiên cứu cắt bỏ (Thiết lập B — Validation)
Khi bổ sung chuỗi lịch sử tiêu thụ điện 10–60 phút trước (`08_lag_features.ipynb`):

| STT | Mô hình / Tổ hợp đặc trưng | Số đặc trưng | CV RMSE (Wh) | Val MAE (Wh) | Val RMSE (Wh) | Val $R^2$ | Nhận xét thực tế |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | Persistence Baseline (`= lag_10m`) | 1 | – | 26.162 | 66.430 | 0.481 | Mốc đối chứng mạnh nhờ tự tương quan bậc 1 ($r = 0.753$). |
| 2 | Lasso (`alpha=1`) + `full_lag` | 38 | 67.290 | 26.799 | 60.043 | 0.576 | Giảm **29.6%** Val RMSE so với Lasso không có biến trễ. |
| 3 | MLP (`16`) + `full_lag` | 38 | 70.366 | 27.723 | 59.434 | 0.585 | Giảm **33.5%** Val RMSE nhưng tốc độ chậm hơn và kém mô hình cây. |
| 4 | Random Forest (`leaf=50`) + `full_lag` | 38 | 65.661 | 25.858 | 57.745 | 0.608 | Giảm **31.8%** Val RMSE, vượt Persistence 13.1%. |
| 5 | HistGradientBoosting + `full_lag` | 38 | 65.623 | 26.174 | 57.355 | 0.613 | Đầy đủ cảm biến + thời gian + lag (dư thừa 26 biến môi trường). |
| 6 | HistGradientBoosting + `lag_time + lights` | 13 | 65.372 | **24.744** | **56.838** | **0.620** | Tương đương `lag_time` nhưng phụ thuộc thêm cảm biến đèn. |
| 7 | **HistGradientBoosting + `lag_time` (Chọn)** | **12** | **65.155** | 25.031 | 56.901 | 0.619 | **Tối ưu nhất:** CV RMSE thấp nhất, gọn nhẹ, không cần cảm biến nhiệt/ẩm. |

### 5.3. Bảng đánh giá chính thức trên tập Test độc lập (`07/05/2016 – 27/05/2016`, $n = 2.961$)
Mô hình được huấn luyện lại trên toàn bộ `Train + Validation` và đánh giá **duy nhất một lần** trên tập Test (`09_final_evaluation.ipynb`):

| Thiết lập thực nghiệm | Mô hình | Test MAE (Wh) | Test RMSE (Wh) | Test $R^2$ | Test MAPE (%) | Đánh giá & Phân tích |
|---|---|---:|---:|---:|---:|---|
| **A – Không lịch sử điện** | Baseline theo giờ | 46.490 | 84.880 | 0.128 | 46.347 | Giữ ổn định theo nhịp giờ trong ngày (dự đoán TB `98.1 Wh` vs thực tế `96.9 Wh`). |
| **A – Không lịch sử điện** | Lasso (`alpha=1`) | 48.985 | 84.169 | 0.142 | 53.162 | Tốt nhất ở Thiết lập A nhưng chỉ hơn Baseline theo giờ `0.71 Wh`. |
| **A – Không lịch sử điện** | Random Forest (`leaf=50`) | 72.112 | 98.252 | -0.169 | 93.583 | **Sụp đổ do trôi dạt theo mùa:** Nhiệt độ tháng 5 cao hơn mùa đông khiến cây dự đoán vọt lên `141.8 Wh`. |
| **A – Không lịch sử điện** | HistGradientBoosting | 73.608 | 99.931 | -0.209 | 95.755 | Cùng hiện tượng trôi dạt phân phối nhiệt độ (`T9` vượt ngưỡng max Train+Val ở 18.2% mẫu Test). |
| **B – Có lịch sử điện** | Persistence (`= lag_10m`) | 26.738 | 66.837 | 0.459 | 21.513 | Mốc tham chiếu mạnh cho dự báo ngắn hạn 10 phút kế tiếp. |
| **B – Có lịch sử điện** | Lasso (`alpha=1`, `lag_time`) | 26.795 | 60.576 | 0.556 | 24.373 | Khắc phục hoàn toàn hiện tượng trôi mùa, giảm **9.4%** RMSE so với Persistence. |
| **B – Có lịch sử điện** | Random Forest (`leaf=50`, `lag_time`) | 25.589 | 58.907 | 0.580 | 22.521 | Hiệu năng xấp xỉ HGB nhưng MAE cao hơn `0.34 Wh` và dung lượng file lớn hơn. |
| **B – Có lịch sử điện** | **HistGradientBoosting (`lag_time`)** | **25.248** | **58.888** | **0.580** | **22.025** | **MÔ HÌNH TRIỂN KHAI CHÍNH THỨC:** Giảm **11.9%** RMSE so với Persistence và **30.0%** so với Thiết lập A. |

---

## 6. Tổng hợp phát hiện nghiên cứu (RQ1 – RQ4) và định hướng ứng dụng

| Câu hỏi nghiên cứu | Phát hiện thực nghiệm chính | Chiến lược & Định hướng ứng dụng thực tế |
|---|---|---|
| **RQ1: Cảm biến môi trường dự đoán điện năng tốt đến đâu?** | Nếu **không có lịch sử điện** (Thiết lập A), toàn bộ 24 cảm biến nhiệt độ, độ ẩm và thời tiết chỉ đạt $R^2 = 0.142$ (Lasso), gần như không vượt trội so với việc chỉ biết giờ trong ngày ($R^2 = 0.128$). | **Tích hợp đồng hồ thông minh (Smart Meter):** Không thể chỉ lắp cảm biến nhiệt độ/độ ẩm phòng để ước lượng chính xác phụ tải thiết bị gia dụng; hệ thống HEMS bắt buộc phải đọc dữ liệu công tơ điện thời gian thực. |
| **RQ2: Mô hình phi tuyến có vượt trội mô hình tuyến tính không?** | Trên tập Validation (A), HGB nhỉnh hơn Lasso; nhưng trên tập Test (A), **cây quyết định và HGB sụp đổ ($R^2 < 0$)** do quan hệ nhiệt độ – điện năng thay đổi theo mùa (từ mùa đông sang mùa hè). | **Kiểm soát trôi dạt phân phối (Concept/Covariate Drift):** Với dữ liệu chuỗi thời gian có tính mùa vụ mạnh, tuyệt đối không dùng mô hình cây đơn thuần thiếu biến neo tự hồi quy vì cây không thể ngoại suy vượt miền giá trị huấn luyện. |
| **RQ3: Những đặc trưng nào quan trọng nhất?** | Ở Thiết lập A, thời gian trong ngày (`nsm`, `hour_sin`) và nhiệt độ phòng giặt (`T3`) quan trọng nhất; **10/30 đặc trưng** có độ quan trọng không hơn biến nhiễu ngẫu nhiên `rv1`. Ở Thiết lập B, `lag_10m` chi phối áp đảo (`+44.186 Wh` RMSE khi xáo trộn). | **Tối ưu chi phí phần cứng IoT:** Loại bỏ hoàn toàn 24 cảm biến nhiệt/ẩm và cảm biến đèn dư thừa giúp giảm chi phí lắp đặt phần cứng, loại bỏ đa cộng tuyến và rút ngắn thời gian suy luận xuống dưới 1 ms. |
| **RQ4: Lịch sử tiêu thụ gần mang lại giá trị gì?** | Bổ sung tiêu thụ 10–60 phút trước giúp giảm RMSE **~30%** ($84.2 \rightarrow 58.9\text{ Wh}$) và nâng $R^2$ lên **$0.580$**; khi đó các cảm biến môi trường không còn đóng góp thêm thông tin hữu ích. | **Vận hành dự báo thời gian thực gọn nhẹ:** Chỉ cần lưu bộ đệm trượt **60 phút gần nhất** (6 mẫu đo công suất) kết hợp đồng hồ hệ thống là đủ để triển khai cảnh báo đỉnh phụ tải và điều phối thiết bị tự động. |

---

## 7. Sản phẩm bàn giao

1. **`DoAnCuoiKy/src/`**: Bộ mã nguồn Python hoàn chỉnh theo kiến trúc module (`config.py`, `data_loader.py`, `features.py`, `split.py`, `preprocessing.py`, `train.py`, `evaluate.py`, `predict.py`, `visualization.py`).
2. **`DoAnCuoiKy/notebooks/01_data_overview.ipynb` – `09_final_evaluation.ipynb`**: Chuỗi 9 notebook thực nghiệm có chú thích đầy đủ, kèm nhật ký kiểm thử độ ổn định 10 vòng lặp (`NHAT_KY_CHAY.md` & `test_runs/logs/vong00–vong10.md`).
3. **`DoAnCuoiKy/docs/`**: Hệ thống 5 tài liệu cơ sở lý thuyết, phát biểu bài toán, tổng quan nghiên cứu liên quan và danh mục tài liệu tham khảo chuẩn APA.
4. **`DoAnCuoiKy/models/best_model.joblib` & `best_model_info.json`**: Mô hình `HistGradientBoostingRegressor` tối ưu đã đóng gói sẵn cùng siêu tham số và kết quả tập Test.
5. **`DoAnCuoiKy/app/app.py`**: Ứng dụng web demo tương tác bằng **Streamlit** cho phép trực quan hóa chuỗi dự báo theo ngày, giả lập thông số đầu vào và tra cứu chỉ số mô hình.
6. **`DoAnCuoiKy/tests/`**: Bộ 15 kiểm thử đơn vị tự động bằng `pytest` đảm bảo tính toàn vẹn dữ liệu và không rò rỉ tương lai.
7. **`DoAnCuoiKy/reports/figures/` & `reports/tables/`**: 23 biểu đồ trực quan hóa độ phân giải cao và 7 tệp bảng số liệu định lượng phục vụ báo cáo, slide và poster.
8. **`Experiment_Log_Nhom14.xlsx` & `Lich_su_lam_viec_ML_Nhom14.xlsx`**: Nhật ký thực nghiệm khoa học (37 lượt chạy mô hình + biểu đồ so sánh) và bảng lịch sử làm việc chia đều 4 thành viên (25%/người).
9. **`Challege 1/`, `Challege 2/` & `Lab02/` – `Lab05/`**: Mã nguồn, notebook, báo cáo và file kết quả nộp Kaggle của toàn bộ các bài tập trong học phần.
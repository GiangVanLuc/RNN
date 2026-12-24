# Dự báo chuỗi thời gian bằng RNN

So sánh mạng RNN một lớp cài đặt bằng PyTorch và Keras 3 với phương pháp lấy giá trị quan sát gần nhất (persistence) trên hai chuỗi thời gian.

## Dữ liệu

| Chuỗi | Quy mô | Nguồn |
|---|---|---|
| Cổ phiếu AAPL | 1.259 phiên, 08/02/2013–07/02/2018 | S&P 500 dataset, bản công khai của Plotly |
| Doanh thu Online Retail II | 739 ngày, 01/12/2009–09/12/2011 | UCI, doi: 10.24432/C5CG6D (CC BY 4.0) |

Hai tệp dữ liệu nguồn không nằm trong repo vì dung lượng lớn. Tải bằng `python download_datasets.py`. Số dòng và mã SHA-256 để đối chiếu có trong `DATA_PROVENANCE.txt`.

## Phương pháp

- Chia theo thời gian 70/15/15, không xáo trộn; bộ chuẩn hóa chỉ ước lượng trên tập huấn luyện.
- Cửa sổ 20 phiên với AAPL và 14 ngày với Online Retail II; dự báo một bước.
- RNN một lớp, 32 nơ-ron ẩn, Adam với tốc độ học 0,001, hàm mất mát MSE.

## Kết quả trên tập kiểm tra

| Chuỗi | Mô hình | MAE | RMSE | R² |
|---|---|---|---|---|
| AAPL (USD) | PyTorch RNN | 7,43 | 8,09 | 0,381 |
| | Keras SimpleRNN | 5,07 | 6,06 | 0,652 |
| | **Giá trị gần nhất** | **1,50** | **2,11** | **0,958** |
| Online Retail II (GBP) | **PyTorch RNN** | **13.988,93** | **23.330,37** | **0,392** |
| | Keras SimpleRNN | 15.641,86 | 24.924,36 | 0,306 |
| | Giá trị gần nhất | 25.350,69 | 32.867,86 | −0,207 |

RNN tốt hơn phương pháp đối chứng trên chuỗi doanh thu nhưng kém hơn rõ rệt trên AAPL. Kết quả qua ba giá trị khởi tạo nằm trong `results/seed_robustness_summary.json`.

## Thí nghiệm bổ sung

| Nội dung | Lệnh | Kết quả |
|---|---|---|
| Nile, Sunspots, GDP: RNN so với mô hình tuyến tính (10 lần chạy); dự báo mức và tốc độ tăng trưởng GDP; kiểm tra gradient của BPTT; gradient tiêu biến | `python run_small_series.py` | `results/small_series.json` |
| AAPL (dự báo lợi suất) và Online Retail II (thêm thứ trong tuần): Simple RNN, GRU, LSTM và các phương pháp đối chứng | `python run_upgrade.py` | `results/upgrade_aapl.json`, `results/upgrade_retail.json` |

- Trên ba chuỗi nhỏ, RNN không vượt mô hình tuyến tính một cách rõ ràng. Với GDP, dự báo tốc độ tăng trưởng thay cho mức giảm MAE từ 3.213 xuống 67 tỷ USD.
- Trên AAPL, không mạng nào vượt được cách lấy giá gần nhất. Trên Online Retail II, các mạng một tầng có MAE thấp hơn mô hình tuyến tính khoảng 9–11%.
- LSTM 6 tầng không ổn định: cùng khởi tạo nhưng khác số luồng CPU cho MAE từ 13.246 đến 17.831 GBP (`results/stacked_lstm_threads.json`).

Hai chương trình dùng dữ liệu trong `data_small/`; riêng phần AAPL của `run_upgrade.py` cần chạy `download_datasets.py` trước.

## Cài đặt và chạy

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python download_datasets.py
python run_all.py
python run_seed_robustness.py --seeds 42 123 2026
```

`python smoke_test.py` kiểm tra nhanh mã nguồn bằng dữ liệu tổng hợp, không cần tải dữ liệu.

## Cấu trúc thư mục

```text
src/         xử lý dữ liệu, mô hình, thước đo, biểu đồ
data_small/  các chuỗi nhỏ và doanh thu theo ngày, kèm nguồn
notebooks/   sổ tay theo từng thí nghiệm
results/     chỉ số và dự báo trên tập kiểm tra
figures/     biểu đồ
artifacts/   mô hình đã huấn luyện
```

Dữ liệu là dữ liệu lịch sử. Kết quả không phải khuyến nghị đầu tư.

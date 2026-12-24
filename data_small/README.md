# Dữ liệu nhỏ

| Tệp | Nội dung | Nguồn |
|---|---|---|
| `nile.csv` | Lưu lượng sông Nile tại Aswan, 1871–1970 | statsmodels (public domain) |
| `sunspots.csv` | Chỉ số vết đen Mặt Trời theo năm, 1700–2008 | statsmodels (public domain) |
| `us_real_gdp.csv` | GDP thực của Hoa Kỳ theo quý, 1959–2009, trích từ `macrodata` | statsmodels (public domain) |
| `retail_daily.csv` | Doanh thu theo ngày, tổng hợp từ Online Retail II sau khi làm sạch | Chen, D. (2012), UCI, doi: 10.24432/C5CG6D, CC BY 4.0 |

`retail_daily.csv` là dữ liệu đã biến đổi: bỏ dòng trùng, giao dịch hủy và dòng có số lượng hoặc đơn giá không dương,
rồi cộng theo ngày; ngày không có giao dịch nhận giá trị 0. Cách làm nằm ở `src/data_utils.py`.

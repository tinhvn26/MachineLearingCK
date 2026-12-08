# Xây dựng hệ thống dự đoán và phân loại website khả nghi

Bài tiểu luận môn Học máy — Phân loại website hợp pháp và website phishing trên PhiUSIIL.

## 1. Giới thiệu

Đề tài xây dựng và đánh giá mô hình học máy phân loại nhị phân website. Nhóm sử dụng bộ dữ liệu
PhiUSIIL của Prasad và Chandra, tự thực hiện tiền xử lý, trích xuất đặc trưng URL, huấn luyện và đánh giá
bốn thuật toán: Logistic Regression, Decision Tree, Random Forest và Linear SVM.

- Dữ liệu gốc: 235.795 mẫu; sau làm sạch: 235.370 mẫu.
- Đầu vào: 26 đặc trưng URL tự trích xuất và 26 đặc trưng trang web đã có trong dữ liệu.
- Nhãn của chương trình: 0 = Legitimate, 1 = Phishing.
- Tiêu chí chọn mô hình: F1-score của lớp phishing trên tập validation.

## 2. Phương pháp

1. Đọc dữ liệu, kiểm tra nhãn, URL và loại bỏ các bản ghi trùng lặp.
2. Tạo ba nhóm đặc trưng: URL only, Webpage only và Combined.
3. Chia train, validation, test theo nhóm; các mẫu cùng hostname chuẩn hóa hoặc toàn bộ vector URL giống nhau nằm cùng nhóm.
4. Huấn luyện 4 thuật toán trên 3 nhóm đặc trưng (12 tổ hợp); chọn mô hình theo F1-score validation.
5. Khảo sát siêu tham số và tỷ lệ đặc trưng giữ lại trên validation.
6. Huấn luyện lại trên train + validation; đánh giá trên test, lưu mô hình, bảng và biểu đồ.

Các bước điền giá trị thiếu, chọn đặc trưng và chuẩn hóa (với mô hình tuyến tính) được fit trong pipeline
trên dữ liệu huấn luyện. Tập test không được dùng để lựa chọn cấu hình.
Phương pháp random stratified split được dùng trong một thực nghiệm đối chiếu.

## 3. Kết quả thực nghiệm trong báo cáo

Kết quả dưới đây đọc từ các biểu đồ do nhóm cung cấp từ lần chạy Kaggle, trên 46.718 mẫu test của phương pháp chia theo nhóm.

| Thuật toán          | Accuracy | F1-score (phishing) |
| ------------------- | -------: | ------------------: |
| Logistic Regression |   99,62% |              99,55% |
| Decision Tree       |   99,73% |              99,69% |
| Random Forest       |   99,84% |              99,82% |
| Linear SVM          |   99,77% |              99,73% |

![So sánh bốn thuật toán](results/report_run/figures/03_model_comparison.png)

Random Forest với nhóm kết hợp gồm 52 đặc trưng phân loại đúng 46.644 mẫu, sai 74 mẫu
(68 mẫu phishing bị bỏ sót, 6 mẫu hợp pháp bị cảnh báo nhầm).
Precision và Recall của lớp phishing lần lượt xấp xỉ 99,97% và 99,66%.

| Nhóm đặc trưng (Random Forest) | Accuracy | F1-score (phishing) |
| ------------------------------ | -------: | ------------------: |
| URL only                       |   85,23% |              80,43% |
| Webpage only                   |   99,75% |              99,71% |
| Combined                       |   99,84% |              99,82% |

![Ảnh hưởng của nhóm đặc trưng](results/report_run/figures/04_feature_groups.png)

![Ma trận nhầm lẫn](results/report_run/figures/07_final_confusion_matrix.png)

Các biểu đồ còn lại và bảng số liệu của báo cáo nằm trong [results/report_run](results/report_run/README.md).
Kết quả này chưa chứng minh hiệu năng tương đương trên website mới hoặc bộ dữ liệu độc lập.

## 4. Cấu trúc thư mục

```text
phishing-website-detection/
├── README.md
├── requirements.txt
├── train.py
├── notebooks/
│   └── PhiUSIIL_Independent_Model_Kaggle.ipynb
├── src/
│   ├── url_features.py
│   ├── data_preparation.py
│   └── predict_url.py
├── data/
│   └── PhiUSIIL_Phishing_URL_Dataset.csv
├── results/
│   └── report_run/
│       ├── figures/
│       └── *.csv
├── tests/
│   └── test_pipeline.py
└── .gitignore
```

`train.py` cung cấp các bước thực nghiệm như notebook, với tham số dòng lệnh và biểu đồ được lưu trực tiếp
thay vì hiển thị tương tác. Các hàm tiền xử lý và trích xuất đặc trưng nằm trong `src/`.

## 5. Chạy thực nghiệm

### 5.1. Trên Kaggle (khuyến nghị)

1. Import notebook tại [notebooks/PhiUSIIL_Independent_Model_Kaggle.ipynb](notebooks/PhiUSIIL_Independent_Model_Kaggle.ipynb).
2. Thêm [PhiUSIIL Phishing URL Dataset](https://www.kaggle.com/datasets/ndarvind/phiusiil-phishing-url-dataset) bằng Add Input.
3. Chọn CPU; nếu notebook không tự nhận diện CSV, điền đường dẫn CSV vào biến `DATA_PATH` ở ô cấu hình.
4. Chạy tuần tự tất cả các ô.
5. Tải tệp `PhiUSIIL_Independent_Model_Results.zip` từ Output. Tệp chứa mô hình, bảng số liệu, biểu đồ và mã dự đoán.

Notebook thực nghiệm của nhóm: [Kaggle — report-ml](https://www.kaggle.com/code/tinhvn2006/report-ml).

### 5.2. Trên máy cá nhân

Sử dụng Python 3.12, mở terminal tại thư mục gốc repository.

```bash
python -m venv .venv
```

Windows PowerShell: `.\.venv\Scripts\Activate.ps1`.
Linux/macOS: `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
```

Chạy chương trình:

```bash
python train.py --csv "data/PhiUSIIL_Phishing_URL_Dataset.csv"
```

Có thể thay đổi đường dẫn CSV và thư mục đầu ra qua `--csv` và `--output-dir`.

Mặc định, mô hình, metadata, bảng và hình được xuất trong
`working/phiusiil_independent_results/`; tệp ZIP kết quả được lưu tại `working/`.
Các phiên bản trong requirements là cấu hình kiểm tra cục bộ, không phải xác nhận phiên bản thư viện của lần chạy Kaggle.
Khi chạy ở môi trường khác, số lượng mẫu từng tập và điểm số có thể khác báo cáo.
Để tái lập chính xác hơn, cần cùng CSV, phiên bản thư viện và seed (42).

### 5.3. Dự đoán bằng mô hình đã huấn luyện

Sau khi chạy huấn luyện thành công:

```bash
python working/phiusiil_independent_results/model/predict_url.py "https://example.org/"
```

Chế độ chỉ dùng URL không truy cập website và không dùng 26 đặc trưng trang web.
Nếu muốn sử dụng mô hình đầy đủ đã chọn, phải cung cấp các đặc trưng số trang web
đúng schema trong `model_info.json`:

```bash
python working/phiusiil_independent_results/model/predict_url.py "https://example.org/" --webpage-features "webpage_features.json"
```

Tệp JSON cần có đủ 26 trường số theo danh sách `webpage_features`. Chương trình hiện chưa tự thu thập
những trường này từ website mới. Kết quả 99,84% thuộc mô hình kết hợp trên dữ liệu kiểm tra, không phải
độ chính xác của chức năng chỉ nhập URL ngoài thực tế.

Nếu đã có ZIP kết quả từ Kaggle, có thể giải nén và chạy `model/predict_url.py` trong gói đó.
Chỉ nạp các tệp joblib do chính nhóm tạo hoặc từ nguồn tin cậy.

### 5.4. Kiểm tra mã nguồn

```bash
python -m unittest discover -s tests -v
```

Kiểm tra trích xuất đặc trưng, chuẩn hóa URL, chuyển đổi nhãn, chia nhóm không trùng và kiểm tra số liệu báo cáo.
Các bài kiểm tra nhanh không cần bộ dữ liệu thật.

## 6. Nguồn dữ liệu

- [PhiUSIIL — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset).
- [PhiUSIIL — Kaggle](https://www.kaggle.com/datasets/ndarvind/phiusiil-phishing-url-dataset).
- A. Prasad and S. Chandra, "PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning," _Computers & Security_, vol. 136, Art. no. 103545, 2024. [DOI: 10.1016/j.cose.2023.103545](https://doi.org/10.1016/j.cose.2023.103545).

## 7. Hạn chế và hướng phát triển

- Khả năng tổng quát hóa trên website mới chưa được kiểm chứng bằng bộ dữ liệu ngoài PhiUSIIL.
- Chế độ kết hợp yêu cầu đặc trưng trang web đã được trích xuất.
- Hướng phát triển: tự động trích xuất đặc trưng an toàn, kiểm tra trên dữ liệu độc lập và giảm bỏ sót website phishing.

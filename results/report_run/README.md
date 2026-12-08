# Kết quả dùng trong báo cáo

Thư mục này lưu 9 biểu đồ từ lần chạy Kaggle do nhóm cung cấp cho tiểu luận.
Các bảng CSV về so sánh mô hình, nhóm đặc trưng, cách chia dữ liệu, tuning và ROC–PR
được chép từ giá trị hiển thị trên các biểu đồ (làm tròn 4 chữ số thập phân).
Bảng ma trận nhầm lẫn lấy số đếm từ hình 07; precision, recall, F1 và accuracy trong
`final_model_metrics.csv` được tính trực tiếp từ bốn ô đó.
`grouped_split_counts.csv` ghi số lượng mẫu của phương pháp chia theo nhóm dùng trong mục 3.3 của báo cáo.

Đây không phải toàn bộ log của notebook. Không bổ sung các chỉ số chưa thể đọc hoặc tính từ kết quả đã cung cấp.
Các giá trị ROC-AUC và Average Precision hiển thị 1.0000 là giá trị đã làm tròn, không có nghĩa là mọi nhãn được dự đoán đúng.

Khi chạy lại notebook hoặc `train.py`, kết quả mới được ghi vào thư mục đầu ra riêng (`working/` mặc định
trên máy cá nhân). Phiên bản thư viện và cách triển khai thuật toán chia theo nhóm có thể làm kích thước tập
và chỉ số thay đổi so với lần chạy Kaggle trong báo cáo.

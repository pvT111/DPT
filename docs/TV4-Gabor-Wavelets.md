# TV4 – Gabor Wavelets

Module `src/features/gabor.py` mô tả kết cấu bằng 24 bộ lọc Gabor phần thực. Dùng cùng hàm cho ảnh trong kho và ảnh truy vấn.

## Cách tích hợp

```python
from src.features.gabor import extract_features

# gray là mảng NumPy ảnh xám 128 × 128 đã tiền xử lý.
vector = extract_features(gray)
```

Đầu vào là mảng số nguyên hoặc số thực hữu hạn. Ảnh màu, sai kích thước, NaN hoặc Inf gây ValueError. Đầu ra có dạng (48,), kiểu float32. Ảnh đồng màu trả vector 0 nên cần xử lý riêng khi tính Cosine. Các ảnh có đáp ứng khác 0 được chuẩn hóa L2.

**Khi thay bản giả bằng bản thật, cần lập lại chỉ mục Gabor.** Cả hai cùng có 48 chiều nên chỉ kiểm tra kích thước sẽ không phát hiện dữ liệu cũ.

## Tham số và thứ tự vector

| Tham số | Giá trị |
|---|---|
| Bước sóng λ (pixel) | 4, 6, 8, 12 |
| Tần số (chu kỳ/pixel) | 1/4, 1/6, 1/8, 1/12 |
| Góc θ của pháp tuyến với sọc | 0°, 30°, 60°, 90°, 120°, 150° |
| Độ rộng Gaussian σ | λ/2 |
| Kích thước kernel | 13×13, 19×19, 25×25, 37×37 |
| Tỷ lệ γ và pha ψ | 1 và 0 radian |
| Biên ảnh | BORDER_REFLECT_101 |

1. Khi nạp module, OpenCV tạo kernel bằng `cv2.getGaborKernel`. Trừ trung bình từng kernel để giảm ảnh hưởng của độ sáng nền rồi chuẩn hóa năng lượng L2. Tái sử dụng 24 kernel cho mọi ảnh.
2. Chia ảnh cho giá trị tuyệt đối lớn nhất nếu khác 0, trừ độ sáng trung bình và chuyển sang float32.
3. Dùng `cv2.filter2D` với đầu ra có dấu. Lấy trị tuyệt đối của đáp ứng thực trước khi tính trung bình và độ lệch chuẩn để hai dấu không triệt tiêu nhau.
4. Duyệt từng bước sóng theo thứ tự bảng, mỗi bước sóng duyệt đủ 6 góc. Ghép 24 cặp thống kê rồi chia cả vector cho chuẩn L2 nếu khác 0.

Dùng `vector.reshape(4, 6, 2)[i, j]` để lấy cặp trung bình và độ lệch chuẩn đã chuẩn hóa tại bước sóng thứ i và góc thứ j, đếm từ 0. Ví dụ, sọc dọc chu kỳ 8 pixel có đáp ứng trung bình mạnh nhất ở [2, 0], sọc ngang tương ứng ở [2, 3].

## Kiểm thử độc lập

Chạy từ thư mục gốc dự án với Python, NumPy và OpenCV.

```powershell
python -B -m unittest tests.test_gabor -v
```

Nếu đã cài pytest, có thể chạy `python -m pytest tests/test_gabor.py -q -s`.

Sáu bài kiểm tra trong `tests/test_gabor.py` bao gồm ngân hàng lọc, kiểu và độ dài vector, tính lặp lại, ảnh đồng màu, hướng và chu kỳ sọc, đầu vào lỗi và thời gian xử lý. Ảnh được tạo trong bộ nhớ.

Lần chạy với Python 3.14.8, NumPy 2.5.4 và OpenCV 5.0.0 đạt 6/6. Sau một lượt làm nóng, 20 ảnh nhiễu 128×128 mất 0,396 giây, trung bình 19,78 ms/ảnh. Phép đo chỉ tính trích xuất đặc trưng, không gồm đọc ảnh hoặc lập chỉ mục. Tốc độ phụ thuộc máy. Chưa đánh giá độ chính xác tìm kiếm trên Corel-1K.

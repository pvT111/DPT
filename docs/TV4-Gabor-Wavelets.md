# TV4 – Gabor Wavelets

Module `src/features/gabor.py` mô tả kết cấu bằng 24 bộ lọc Gabor phần thực. Dùng cùng hàm cho ảnh trong kho và ảnh truy vấn.

## Cách tích hợp

```python
from src.features.gabor import extract_features

# gray là mảng NumPy ảnh xám 128 × 128 đã tiền xử lý.
vector = extract_features(gray)
```

Đầu vào là mảng số nguyên hoặc số thực hữu hạn. Ảnh màu, sai kích thước, NaN hoặc Inf gây ValueError. Đầu ra có dạng (816,), kiểu float32. Ảnh đồng màu trả vector 0 nên cần xử lý riêng khi tính Cosine. Các ảnh có đáp ứng khác 0 được chuẩn hóa L2.

Sau khi đổi từ 48 sang 816 chiều, chạy `python -X utf8 -m src.build_index` từ thư mục gốc rồi tải lại giao diện.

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
4. Tính trung bình và độ lệch chuẩn toàn ảnh và trong 16 ô 32×32 trên mỗi bản đồ đáp ứng. Duyệt bước sóng trước, góc sau.
5. Chuẩn hóa L2 riêng khối toàn ảnh (48 chiều) và khối lưới (768 chiều), ghép rồi chuẩn hóa L2. Hai khối đóng góp đều vào bình phương khoảng cách. Dùng `vector[48:].reshape(4, 4, 48)[hàng, cột]` để đọc một ô, đánh số từ 0.

Giao diện dùng khoảng cách và điểm tương đồng từ bộ tìm kiếm chung. Điểm 100% biểu thị kết quả gần nhất theo Min-Max của lượt truy vấn. Checkbox Gabor chỉ vẽ hướng vân trên ảnh truy vấn và kết quả. Các ô 8×8 pixel để vẽ nét độc lập với lưới 4×4 dùng khi tìm kiếm.

Dùng `vector[:48].reshape(4, 6, 2)[i, j]` để lấy cặp trung bình và độ lệch chuẩn đã chuẩn hóa tại bước sóng thứ i và góc thứ j, đếm từ 0. Ví dụ, sọc dọc chu kỳ 8 pixel có đáp ứng trung bình mạnh nhất ở [2, 0], sọc ngang tương ứng ở [2, 3].

## Kiểm thử độc lập

Chạy từ thư mục gốc dự án với Python, NumPy và OpenCV.

```powershell
python -B -m unittest tests.test_gabor -v
```

Nếu đã cài pytest, có thể chạy `python -m pytest tests/test_gabor.py -q -s`.

Kiểm thử bao gồm thứ tự ô, trọng số hai khối, hướng vân, dạng vector, ảnh đồng màu, ảnh lỗi, trực quan hóa và tốc độ.

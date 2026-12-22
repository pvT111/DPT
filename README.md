# Hệ thống Tìm kiếm Ảnh Tương tự (CBIR) – Corel-1K

Dự án tìm kiếm ảnh tương tự theo nội dung (Content-Based Image Retrieval) trên tập dữ liệu **Corel-1K** (1.000 ảnh, 10 danh mục) sử dụng ba nhóm đặc trưng hình dạng và kết cấu (**Edge**, **LBP**, **Gabor Wavelets**).

## Trạng thái hiện tại (Phần khung & lõi của Nhóm trưởng – Tài)

- **Đã hoàn thiện (Nhóm trưởng):**
  - `src/dataset_loader.py`, `dataset/metadata.csv`, `dataset/sample_images/` (20 ảnh mẫu, 2 ảnh/lớp)
  - `src/preprocessing.py`: tiền xử lý dùng chung (center-crop giữ tỷ lệ → `128×128` grayscale)
  - `src/build_index.py`: lập chỉ mục toàn bộ Corel-1K lưu vào `artifacts/features.npz`
  - `src/retrieval/fusion.py`: chuẩn hóa Min-Max và tổ hợp trọng số $\alpha, \beta, \gamma$
  - `src/retrieval/search.py`: bộ máy tìm kiếm & xếp hạng Top-K
  - `app.py`: giao diện web Streamlit hoàn chỉnh (chế độ khung tích hợp song song)
  - `tests/test_preprocessing.py`, `tests/test_core_pipeline.py`
- **Đã hoàn thiện (Thành viên 2 – Edge):**
  - `src/features/edge.py`: Gaussian Blur, Canny, Sobel và vector Edge 152 chiều
  - `tests/test_edge.py`: unit test cho phát hiện biên, đặc trưng và trực quan hóa
- **Khung chờ các thành viên khác hoàn thiện trên nhánh riêng:**
  - **Thành viên 3 (`feature/lbp`):** `src/features/lbp.py`, `tests/test_lbp.py`
  - **Thành viên 4 (`feature/gabor`):** `src/features/gabor.py`, `tests/test_gabor.py`
  - **Thành viên 5 (`feature/distance-eval`):** `src/retrieval/distance.py`, `src/evaluation/metrics.py`, `src/evaluation/evaluate.py`

## Module Edge – Thành viên 2

Edge nhận ảnh grayscale `uint8` kích thước `128×128` đã qua `preprocess_image()` và trả vector `np.float32` một chiều, 152 phần tử. Vector gồm spatial gradient orientation histogram (128), spatial edge density (16) và global edge histogram (8).

`128×128` là kích thước ảnh đầu vào, không phải số chiều đặc trưng. Global Edge Histogram tóm tắt hướng gradient toàn ảnh và có quan hệ toán học với phép cộng histogram không gian theo các ô; nó không phải nguồn thông tin độc lập. Giữ block 8D này làm tăng trọng số hướng gradient tổng thể bên cạnh biểu diễn không gian 128D và mật độ biên 16D. Hiện ba block có trọng số bằng nhau sau chuẩn hóa L1; chưa có đối chứng thực nghiệm để kết luận cấu hình này tốt hơn cấu hình khác.

```python
from pathlib import Path

from src.features.edge import extract_features, visualize_edges
from src.preprocessing import preprocess_image

gray = preprocess_image("dataset/corel-1k/africans/0.jpg")
features = extract_features(gray)
print(features.shape, features.dtype)  # (152,), float32
visualize_edges(gray, save_path=Path("artifacts/edge_preview.png"))
```

Chạy kiểm thử Edge độc lập:

```bash
pytest tests/test_edge.py -v
```

Thiết kế thuật toán, chuẩn hóa, kết quả kiểm thử và ví dụ trực quan hóa được mô tả trong [tài liệu bàn giao Edge](docs/EDGE.md).

## Hướng dẫn chạy

### 1. Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### 2. Kiểm tra dữ liệu và tạo `metadata.csv`
```bash
python -m src.dataset_loader
```

### 3. Lập chỉ mục (`artifacts/features.npz`)
```bash
python -m src.build_index
```

### 4. Chạy kiểm thử phần lõi của Nhóm trưởng
```bash
pytest tests/test_preprocessing.py tests/test_core_pipeline.py -v
```

### 5. Khởi chạy giao diện web Streamlit
```bash
streamlit run app.py
```

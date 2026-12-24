# Hệ thống Tìm kiếm Ảnh Tương tự (CBIR) – Corel-1K

Dự án tìm kiếm ảnh tương tự theo nội dung (Content-Based Image Retrieval) trên tập dữ liệu **Corel-1K** (1.000 ảnh, 10 danh mục) sử dụng ba nhóm đặc trưng hình dạng và kết cấu (**Edge**, **LBP**, **Gabor Wavelets**).

## Trạng thái hiện tại (Đã tích hợp đầy đủ các module)

- **Phần khung & giao diện (Nhóm trưởng – Tài):**
  - `src/dataset_loader.py`, `dataset/metadata.csv`, `dataset/sample_images/` (20 ảnh mẫu, 2 ảnh/lớp)
  - `src/preprocessing.py`: tiền xử lý dùng chung (center-crop giữ tỷ lệ → `128×128` grayscale)
  - `src/build_index.py`: lập chỉ mục toàn bộ Corel-1K lưu vào `artifacts/features.npz`
  - `src/retrieval/fusion.py`: chuẩn hóa Min-Max, tính điểm xếp hạng và tổ hợp trọng số $\alpha, \beta, \gamma$
  - `src/retrieval/search.py`: bộ máy tìm kiếm & xếp hạng Top-K
  - `app.py`: giao diện web Streamlit hoàn chỉnh
- **Đặc trưng Edge (`src/features/edge.py`):** Gaussian Blur, Canny, Sobel và vector Edge 152 chiều
- **Đặc trưng LBP (`src/features/lbp.py`):** Uniform LBP ($P=8, R=1$) trên lưới $4\times 4$, vector 160 chiều
- **Đặc trưng Gabor (`src/features/gabor.py`):** Gabor Wavelets 4 bước sóng $\times$ 6 hướng, vector 816 chiều (toàn cục + lưới $4\times 4$)
- **Khoảng cách & Đánh giá (`src/retrieval/distance.py`, `src/evaluation/`):** Chi-square, Euclidean, Cosine; đánh giá Leave-one-out (`Precision@K`, `Recall@K`, `mAP`) xuất ra `artifacts/eval_results.csv` và `artifacts/eval_comparison.png`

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

### 4. Chạy toàn bộ kiểm thử
```bash
pytest -v
```

### 5. Chạy đánh giá định lượng Leave-one-out
```bash
python -m src.evaluation.evaluate
```

### 6. Khởi chạy giao diện web Streamlit
```bash
streamlit run app.py
```

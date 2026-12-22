# Hệ thống Tìm kiếm Ảnh Tương tự (CBIR) – Corel-1K

Dự án tìm kiếm ảnh tương tự theo nội dung (Content-Based Image Retrieval) trên tập dữ liệu **Corel-1K** (1.000 ảnh, 10 danh mục) sử dụng ba nhóm đặc trưng hình dạng và kết cấu (**Edge**, **LBP**, **Gabor Wavelets**).

## Trạng thái hiện tại (Phần khung & lõi của Nhóm trưởng – Tài)

- **Đã hoàn thiện (Nhóm trưởng):**
  - `src/dataset_loader.py`, `dataset/metadata.csv`, `dataset/sample_images/` (20 ảnh mẫu, 2 ảnh/lớp)
  - `src/preprocessing.py`: tiền xử lý dùng chung (`center_crop` / `letterbox` giữ tỷ lệ → `128×128` grayscale)
  - `src/build_index.py`: lập chỉ mục toàn bộ Corel-1K lưu vào `artifacts/features.npz`
  - `src/retrieval/fusion.py`: chuẩn hóa Min-Max và tổ hợp trọng số $\alpha, \beta, \gamma$
  - `src/retrieval/search.py`: bộ máy tìm kiếm & xếp hạng Top-K
  - `app.py`: giao diện web Streamlit hoàn chỉnh (chế độ khung tích hợp song song)
  - `tests/test_preprocessing.py`, `tests/test_core_pipeline.py`
- **Khung chờ các thành viên khác hoàn thiện trên nhánh riêng:**
  - **Thành viên 2 (`feature/edge`):** `src/features/edge.py`, `tests/test_edge.py`
  - **Thành viên 3 (`feature/lbp`):** `src/features/lbp.py`, `tests/test_lbp.py`
  - **Thành viên 4 (`feature/gabor`):** `src/features/gabor.py`, `tests/test_gabor.py`
  - **Thành viên 5 (`feature/distance-eval`):** `src/retrieval/distance.py`, `src/evaluation/metrics.py`, `src/evaluation/evaluate.py`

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

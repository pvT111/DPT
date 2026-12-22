# Kế hoạch Setup và Triển khai Hệ thống CBIR (Corel-1K)

> **Spec:** [ke_hoach.md](../../ke_hoach.md)

**Mục tiêu:** Xây dựng hoàn chỉnh hệ thống tìm kiếm ảnh tương tự theo nội dung (CBIR) trên tập Corel-1K với 3 bộ trích xuất đặc trưng (Edge, LBP, Gabor), bộ máy tìm kiếm đa đặc trưng (Min-Max Normalization + Weighted Fusion), chương trình đánh giá định lượng (`Precision@K`, `Recall@K`, `mAP`, thời gian thực thi) và giao diện web Streamlit.

**Kiến trúc & Công nghệ:**
- **Ngôn ngữ:** Python 3.14
- **Thư viện:** `numpy`, `opencv-python`, `scikit-image`, `scipy`, `pandas`, `matplotlib`, `streamlit`, `pillow`, `pytest`
- **Cấu trúc thư mục:** Tuân thủ Mục V của `ke_hoach.md` (`dataset/`, `artifacts/`, `src/`, `tests/`, `app.py`, `requirements.txt`, `README.md`)
- **Luồng Git:** Khởi tạo repo `main`, kèm các nhánh phân công (`feature/core-pipeline-ui`, `feature/edge`, `feature/lbp`, `feature/gabor`, `feature/distance-eval`), phát triển có kiểm thử và hợp nhất sạch về `main`.

## Ràng buộc toàn cục (từ `ke_hoach.md`)
- Tập dữ liệu Corel-1K: 1.000 ảnh, 10 lớp × 100 ảnh.
- Tiền xử lý dùng chung cho cả Indexing và Query: giữ tỷ lệ khung hình (*center-crop* vuông trước khi resize), kích thước `128x128`, ảnh xám (`uint8`).
- Giao diện hàm chuẩn cho 3 module đặc trưng: `extract_features(image: np.ndarray) -> np.ndarray`, trả về vector 1D `np.float32`, không rỗng, không `NaN`/`Inf`, độ dài cố định.
- Không dùng Deep Learning, không dùng Color Histogram.
- Lưu vector đặc trưng tại `artifacts/features.npz` và metadata tại `dataset/metadata.csv`.
- Chuẩn hóa Min-Max từng vector khoảng cách về $[0, 1]$ trước khi cộng trọng số ($\alpha + \beta + \gamma = 1$).

## Các giai đoạn thực hiện

### Bước 1: Setup môi trường, Git và dữ liệu
- Cài đặt thư viện còn thiếu (`streamlit`, `scikit-image`) và chốt `requirements.txt`.
- Khởi tạo Git repository (`main`), cấu hình `.gitignore`.
- Sao chép `Corel-1K/` sang `dataset/corel-1k/` (giữ nguyên `Corel-1K/` gốc), tạo `dataset/sample_images/` gồm 20 ảnh mẫu (2 ảnh/lớp) và commit lên repo.

### Bước 2: Quản lý dữ liệu và Tiền xử lý (`dataset_loader.py`, `preprocessing.py`)
- `src/dataset_loader.py`: Quét `dataset/corel-1k/`, kiểm tra toàn vẹn ảnh (`validate_dataset`), sinh `dataset/metadata.csv` (`image_id`, `filepath`, `category`), hỗ trợ nạp metadata và danh sách ảnh mẫu.
- `src/preprocessing.py`: `preprocess_image(source, target_size=(128, 128), method="center_crop") -> np.ndarray` hỗ trợ đường dẫn file, `bytes`/stream upload, PIL Image và `np.ndarray`; chuẩn hóa center-crop + resize `128x128` + grayscale `uint8`.
- Kiểm thử: `tests/test_preprocessing.py`.

### Bước 3: Ba module trích xuất đặc trưng (`edge.py`, `lbp.py`, `gabor.py`)
- `src/features/edge.py`: Gaussian blur + Canny & Sobel gradients; trích xuất lưới không gian $4 \times 4$ histogram hướng biên + mật độ biên Canny + histogram hướng biên toàn cục; chuẩn hóa L1; hàm `visualize_edges`.
- `src/features/lbp.py`: Uniform LBP ($P=8, R=1$) trên lưới không gian $4 \times 4$ (16 × 10 = 160 chiều); chuẩn hóa L1; hàm `compute_lbp_map`.
- `src/features/gabor.py`: Ngân hàng 24 bộ lọc Gabor (4 tần số × 6 hướng) dùng `cv2.getGaborKernel` và `cv2.filter2D` (cache kernel để tối ưu tốc độ); trích xuất $\mu, \sigma$ (48 chiều); chuẩn hóa L2.
- Kiểm thử: `tests/test_edge.py`, `tests/test_lbp.py`, `tests/test_gabor.py`.

### Bước 4: Phép đo khoảng cách, Kết hợp, Lập chỉ mục và Tìm kiếm
- `src/retrieval/distance.py`: Vectorized `chi_square_distance`, `euclidean_distance`, `cosine_distance`, `minmax_normalize`.
- `src/retrieval/fusion.py`: `normalize_weights`, `fuse_distances` (Min-Max từng vector khoảng cách + tổ hợp tuyến tính $\alpha, \beta, \gamma$).
- `src/build_index.py`: Trích xuất đồng thời 3 nhóm đặc trưng cho 1.000 ảnh, kiểm tra `NaN`/`Inf`, lưu `artifacts/features.npz` và báo cáo thời gian lập chỉ mục.
- `src/retrieval/search.py`: `FeatureIndex` & `search_similar` hỗ trợ 4 chế độ (`edge`, `lbp`, `gabor`, `combined`), tự loại bỏ ảnh truy vấn nếu trùng ID/filepath, trả về Top-K.

### Bước 5: Đánh giá định lượng (`metrics.py`, `evaluate.py`)
- `src/evaluation/metrics.py`: `precision_at_k`, `recall_at_k`, `average_precision`, `mean_average_precision`.
- `src/evaluation/evaluate.py`: Đánh giá Leave-one-out trên toàn bộ 1.000 ảnh cho 4 chế độ (`Precision@5/10/20`, `Recall@5/10/20`, `mAP`, thời gian truy vấn trung bình), xuất `artifacts/eval_results.csv`, `artifacts/eval_per_class.csv`, và biểu đồ `artifacts/eval_comparison.png`.
- Kiểm thử: `tests/test_retrieval_and_eval.py`.

### Bước 6: Giao diện Web Streamlit (`app.py`)
- Giao diện tải ảnh lên hoặc chọn từ `dataset/sample_images/` (hoặc toàn tập).
- Chọn chế độ (`combined`, `edge`, `lbp`, `gabor`), chỉnh trọng số $\alpha, \beta, \gamma$, chọn Top-K (5, 10, 20).
- Hiển thị ảnh truy vấn, ảnh đã tiền xử lý & trực quan hóa Edge/LBP, lưới kết quả Top-K kèm nhãn danh mục và điểm khoảng cách, xử lý lỗi rõ ràng.

### Bước 7: Kiểm thử toàn diện, Nghiệm thu & Tài liệu (`README.md`)
- Chạy `pytest -v` cho toàn bộ test suite.
- Chạy `python -m src.build_index` và `python -m src.evaluation.evaluate`.
- Kiểm tra khởi chạy `streamlit run app.py`.
- Hợp nhất các nhánh về `main` và hoàn thiện `README.md`.

# Kế hoạch Đơn giản hóa Code phần Tài (Chuẩn bị Kiểm tra Vấn đáp)

**Mục tiêu:** Rút gọn toàn bộ code phần Nhóm trưởng (Tài) để dễ đọc, dễ hiểu và dễ giải thích từng dòng khi kiểm tra vấn đáp, nhưng vẫn giữ nguyên 100% chức năng tối thiểu trong [ke_hoach.md](../../../ke_hoach.md) và không ảnh hưởng giao diện kết nối với 4 thành viên còn lại.

**Phạm vi tác động (chỉ sửa phần của Tài):**
- `src/preprocessing.py` (~164 dòng → ~50 dòng)
- `src/dataset_loader.py` (~170 dòng → ~80 dòng)
- `src/build_index.py` (~91 dòng → ~55 dòng)
- `src/retrieval/fusion.py` (~55 dòng → ~40 dòng)
- `src/retrieval/search.py` (~168 dòng → ~75 dòng)
- `app.py` (~271 dòng → ~110 dòng)
- Cập nhật tương ứng: `tests/test_preprocessing.py`, `tests/test_core_pipeline.py`, và docstring hướng dẫn trong `src/evaluation/evaluate.py` (nếu đổi `FeatureIndex` sang `load_index()`).

---

## Chi tiết đơn giản hóa từng file

### Bước 1: Đơn giản hóa `src/preprocessing.py` (~164 → ~50 dòng)
- **Lược bỏ:**
  - Bỏ nhánh `letterbox` (chỉ giữ 1 kỹ thuật chuẩn là `center_crop` theo khuyến nghị của `ke_hoach.md`).
  - Bỏ hàm `_to_uint8_gray` phức tạp nhiều nhánh float/4-kênh và bỏ bớt kiểm tra `BinaryIO` / `memoryview` dư thừa; dùng thẳng `cv2.imdecode(..., cv2.IMREAD_GRAYSCALE)` cho đường dẫn file / `bytes` và `Image.convert("L")` cho PIL Image / mảng `np.ndarray`.
- **Giữ lại:**
  - `preprocess_image(source, target_size=(128, 128)) -> np.ndarray`: đọc ảnh xám → cắt vuông ở giữa (`center_crop`) để không méo hình → `cv2.resize` về `(128, 128)` `uint8`.
- **Lợi ích khi vấn đáp:** Trình bày trọn vẹn trong 3 bước ngắn: *(1) Đọc ảnh xám → (2) Cắt vuông trung tâm giữ tỷ lệ → (3) Resize `128×128`; cả indexing và query gọi đúng 1 hàm này.*

### Bước 2: Đơn giản hóa `src/dataset_loader.py` (~170 → ~80 dòng)
- **Lược bỏ:**
  - Bỏ các hàm phụ rườm rà (`_natural_image_sort_key`, `_to_project_posix` tách riêng); gộp logic sắp xếp tự nhiên thành biểu thức ngắn gọn.
  - Rút gọn thông báo/cấu trúc trả về của `validate_dataset` và `build_metadata_csv` cho thẳng hàng, dễ đọc.
- **Giữ lại:**
  - `validate_dataset()`, `build_metadata_csv()`, `create_sample_images()`, `load_metadata()`, `list_sample_images()`, `resolve_image_path()`.
- **Lợi ích khi vấn đáp:** Giải thích nhanh quy trình quét 10 thư mục Corel-1K, kiểm tra ảnh hỏng bằng `preprocess_image`, xuất `metadata.csv` và lấy 20 ảnh mẫu.

### Bước 3: Đơn giản hóa `src/build_index.py` (~91 → ~55 dòng)
- **Lược bỏ:**
  - Thu gọn phần kiểm tra/đóng gói kết quả trung gian thành vòng lặp trực tiếp: đọc `metadata.csv` → gọi `preprocess_image` → gọi `extract_features` của Edge, LBP, Gabor → kiểm tra `NaN`/`Inf` → `np.savez_compressed("artifacts/features.npz", ...)`.
- **Lợi ích khi vấn đáp:** Rất dễ chỉ ra sự khác biệt giữa **Indexing (Offline)** và **Retrieval (Online)**.

### Bước 4: Giữ gọn `src/retrieval/fusion.py` (~55 → ~40 dòng)
- **Tinh chỉnh:**
  - Giữ đúng 3 hàm tương ứng 3 công thức trong `ke_hoach.md`: `minmax_normalize()`, `normalize_weights()`, `fuse_distances()`.
  - Đặt tên biến rõ nghĩa (`d_edge_norm`, `d_lbp_norm`, `d_gabor_norm`), giảm bớt kiểm tra trùng lặp không cần thiết.
- **Lợi ích khi vấn đáp:** Trả lời trực tiếp câu hỏi *"Tại sao phải chuẩn hóa Min-Max trước khi cộng trọng số?"* ngay trên 15 dòng code.

### Bước 5: Đơn giản hóa `src/retrieval/search.py` (~168 → ~75 dòng)
- **Lược bỏ:**
  - Thay lớp `@dataclass FeatureIndex` bằng hàm `load_index(path=DEFAULT_INDEX_PATH) -> dict` trả về dictionary đơn giản (`edge`, `lbp`, `gabor`, `image_ids`, `filepaths`, `categories`).
  - Bỏ hàm `_find_excluded_mask` tách riêng và bỏ trả về các trường phụ (`similarity`, `edge_distance`, `lbp_distance`, `gabor_distance`, `exclude_filepath`) — chỉ giữ `exclude_image_id` và kết quả chuẩn `{rank, image_id, filepath, category, distance}`.
  - Bỏ tham số `gabor_metric` mở rộng (mặc định dùng `euclidean` theo `ke_hoach.md`, hoặc giữ ngắn gọn 1 dòng).
- **Lợi ích khi vấn đáp:** Dễ giải thích luồng tìm kiếm: *Tiền xử lý ảnh truy vấn → Loại bỏ chính ảnh truy vấn (nếu thuộc dataset) → Tính khoảng cách theo chế độ → Chuẩn hóa/kết hợp → `np.argsort` lấy Top-K.*

### Bước 6: Đơn giản hóa `app.py` (~271 → ~110 dòng)
- **Lược bỏ:**
  - Xóa toàn bộ CSS/HTML tự chế (`st.markdown("<style>...", unsafe_allow_html=True)`), thay bằng widget chuẩn của Streamlit (`st.image`, `st.caption`, `st.write`, `st.columns`).
  - Xóa hàm kiểm tra phản chiếu (`_active_stubs()`, `hasattr(..., "visualize_edges")`), xóa tab đánh giá phụ chưa dùng đến để file `app.py` ngắn gọn, tập trung hoàn toàn vào chức năng tìm kiếm của Giai đoạn 5.
- **Giữ lại đủ 5 chức năng Giai đoạn 5:**
  1. Chọn ảnh từ `sample_images` hoặc tải ảnh từ máy.
  2. Chọn 4 chế độ (`Kết hợp`, `Edge`, `LBP`, `Gabor`) + slider $\alpha, \beta, \gamma$.
  3. Chọn Top-K (`5`, `10`, `20`).
  4. Hiển thị ảnh truy vấn, ảnh tiền xử lý `128×128`, và lưới Top-K ảnh kết quả kèm danh mục & khoảng cách.
  5. Báo lỗi rõ ràng khi chưa có `features.npz` hoặc ảnh đầu vào lỗi.

### Bước 7: Cập nhật test & xác thực sau khi rút gọn
- Cập nhật `tests/test_preprocessing.py` và `tests/test_core_pipeline.py` khớp với giao diện hàm đã rút gọn (bỏ test `letterbox` và cập nhật `load_index()`).
- Cập nhật docstring trong `src/evaluation/evaluate.py` (nhắc `load_index()` thay cho `FeatureIndex.load()`).
- Chạy lại `python -m src.dataset_loader`, `python -m src.build_index`, `pytest -v`, và `streamlit.testing.v1.AppTest` cho `app.py`.
- Merge thay đổi vào `main`, đồng bộ 4 nhánh thành viên và push lên `origin/main` (nếu người dùng yêu cầu).

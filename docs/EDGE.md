# Bàn giao module Edge – Thành viên 2

**Dự án:** Tìm kiếm ảnh tương tự CBIR trên Corel-1K
**Branch:** `duong`
**Ngày kiểm tra:** 2026-12-22

## 1. Nhiệm vụ và đầu ra

Edge là nhóm đặc trưng hình dạng trong hệ thống CBIR. Module mô tả hướng và vị trí các đường biên bằng Sobel, Canny và các histogram không gian; kết quả được dùng để so sánh ảnh truy vấn với ảnh đã lập chỉ mục.

Phạm vi Thành viên 2 theo [kế hoạch dự án](../ke_hoach.md), Mục IV:

- Cài đặt phát hiện biên và trích xuất vector hình dạng.
- Chuẩn hóa đầu ra, viết unit test và cung cấp ảnh minh họa.
- Bàn giao `src/features/edge.py` cùng `tests/test_edge.py`.

## 2. Cơ sở thuật toán

### Gaussian Blur

Ảnh xám đầu vào được làm mượt trước khi tính biên để giảm nhiễu cao tần:

$$
I_G = G_{\sigma=1.0,\,5\times5} * I
$$

Code dùng kernel Gaussian `5×5`, `sigma=1.0`. Kích thước kernel giữ nhỏ để giảm nhiễu cục bộ mà không làm mất quá nhiều cấu trúc ở ảnh chuẩn `128×128`.

### Canny Edge Detection

Canny chạy trên ảnh đã Gaussian Blur với hai ngưỡng `50` và `150`. Kết quả là ảnh nhị phân `uint8` cùng kích thước đầu vào; pixel biên có giá trị `255`, pixel không phải biên là `0`.

### Sobel Gradient

Sobel `3×3` chạy trên ảnh đã làm mượt, dùng đầu ra `CV_32F` để giữ được đạo hàm có dấu:

$$
G_x = \frac{\partial I_G}{\partial x}, \qquad
G_y = \frac{\partial I_G}{\partial y}
$$

Magnitude và orientation được tính như sau:

$$
M(x,y)=\sqrt{G_x(x,y)^2+G_y(x,y)^2}, \qquad
\theta(x,y)=\operatorname{atan2}(G_y(x,y),G_x(x,y))
$$

`M` biểu diễn độ mạnh của gradient; `theta` là góc theo radians trong miền kết quả của `atan2`.

### Gradient Orientation Histogram và Global Edge Histogram

Histogram dùng hướng không phân biệt cực tính của biên:

$$
\theta_u = \theta \bmod \pi
$$

Miền góc `[0, π)` được chia thành 8 bins. Mỗi pixel đóng góp magnitude của gradient vào bin tương ứng:

$$
h_b = \sum_{(x,y):\,\theta_u(x,y)\in b} M(x,y)
$$

Histogram được chuẩn hóa L1: `h / sum(h)`. Trường hợp không có gradient trả về histogram zero để tránh chia cho 0. Trước khi cộng bins, magnitude được chia cho magnitude lớn nhất; phép co giãn dương này không làm thay đổi histogram sau L1, đồng thời hạn chế tràn số khi cộng.

`compute_gradient_orientation_histogram()` nhận trực tiếp magnitude và orientation. `compute_global_edge_histogram()` là hàm tiện ích cấp ảnh, gọi Sobel rồi tạo histogram toàn ảnh.

Global histogram không phải nguồn thông tin độc lập với các histogram không gian: nếu cộng các histogram ở 16 ô sau khi đã cân theo tổng magnitude từng ô, ta thu được cùng histogram hướng toàn ảnh (ngoại trừ sai số số học). Block 8D được giữ để biểu diễn trực tiếp phần tổng hợp đó trong vector cuối và do đó tái trọng số hướng gradient tổng thể; khi so sánh vector, ảnh hưởng tổng hợp của hướng gradient được thể hiện ở cả block không gian lẫn block global.

### Spatial Gradient Orientation Histogram

Ảnh gradient được chia thành lưới `4×4`. Với mỗi ô, code tính histogram 8 bins; histogram trong ô được chuẩn hóa L1 rồi nhân với tỷ lệ tổng magnitude của ô trên tổng magnitude toàn ảnh. 16 histogram được ghép theo thứ tự hàng trước, cột sau:

$$
H_{\text{spatial}} =
\operatorname{flatten}_{row-major}
\left(
h_{ij}\frac{\sum_{(x,y)\in C_{ij}}M(x,y)}
{\sum_{x,y}M(x,y)}
\right)
$$

Thành phần này có `4×4×8 = 128` chiều và giữ cả thông tin hướng lẫn vị trí tương đối của gradient.

### Spatial Edge Density

Ảnh Canny được chia thành 16 ô kích thước `32×32`. Mật độ mỗi ô là:

$$
d_{ij}=\frac{\text{số pixel Canny trong ô }C_{ij}}{32\times32}
$$

`compute_spatial_edge_density()` trả 16 mật độ thô trong `[0,1]`, theo thứ tự hàng-major. Trong vector cuối, block mật độ được chuẩn hóa L1 nếu tổng khác 0.

### Chuẩn hóa vector cuối

Vector gồm ba block, mỗi block được chuẩn hóa phù hợp rồi gán trọng số bằng nhau `1/3`:

| Thành phần | Số chiều |
|---|---:|
| Spatial Gradient Orientation Histogram (`4×4×8`) | 128 |
| Spatial Edge Density (`4×4`) | 16 |
| Global Edge Histogram (`8 bins`) | 8 |
| **Tổng** | **152** |

Sau khi ghép, toàn vector tiếp tục được chuẩn hóa L1 nếu có giá trị khác 0. Ảnh đồng nhất có vector zero 152 chiều. Mọi đầu ra đều là vector một chiều `np.float32`.

Với ảnh có gradient, có thể viết phép ghép trước bước hiệu chỉnh L1 cuối là:

$$
v = \left[\frac{1}{3}H_{\text{spatial}},
          \frac{1}{3}\frac{d}{\lVert d\rVert_1},
          \frac{1}{3}H_{\text{global}}\right]
$$

Trong đó `H_spatial` và `H_global` có tổng L1 bằng 1, còn `d` là 16 mật độ Canny thô. Mỗi block vì thế đóng góp tổng khối bằng `1/3`; bước chuẩn hóa vector cuối xử lý sai số làm tròn. Nếu không có gradient và không có pixel Canny, kết quả giữ nguyên vector zero.

## 3. Thiết kế module

### Cấu trúc và hàm

| Hàm | Đầu vào | Đầu ra / chức năng |
|---|---|---|
| `_validate_image()` | Mảng ảnh | Yêu cầu `np.ndarray`, grayscale, shape `(128,128)`, dtype `uint8`; kiểu sai gây `TypeError`, shape sai gây `ValueError`. |
| `gaussian_blur()` | Ảnh grayscale chuẩn | Ảnh blur `128×128`, `uint8`. |
| `compute_edge_map()` | Ảnh grayscale chuẩn | Canny edge map `128×128`, `uint8`. |
| `compute_sobel_gradients()` | Ảnh grayscale chuẩn | `(dx, dy, magnitude, orientation)`, mỗi mảng `128×128`, `float32`. |
| `compute_gradient_orientation_histogram()` | Magnitude và orientation 2D cùng shape | Histogram 8 bins, `float32`, L1 hoặc zero khi không có gradient. |
| `compute_global_edge_histogram()` | Ảnh grayscale chuẩn | Histogram hướng gradient toàn ảnh, 8 chiều. |
| `compute_spatial_edge_density()` | Ảnh grayscale chuẩn | Vector mật độ Canny 16 chiều, `float32`. |
| `extract_features()` | Ảnh grayscale chuẩn | Vector Edge 152 chiều, `float32`, hữu hạn, không âm. |
| `visualize_edges()` | Ảnh grayscale chuẩn; `save_path` tùy chọn | Ảnh montage RGB `uint8` gồm sáu panel; tùy chọn lưu PNG/JPG/JPEG/BMP. |

`visualize_edges()` không thay đổi ảnh đầu vào. Ảnh không đúng kiểu, dtype hoặc kích thước bị từ chối rõ ràng. Phần ghi file tạo thư mục cha nếu cần; định dạng không hỗ trợ gây `ValueError`, lỗi mã hóa/lưu được báo thành exception.

### Đánh giá yêu cầu Thành viên 2

| Yêu cầu | Trạng thái | Bằng chứng |
|---|---|---|
| Cài đặt phát hiện biên | Hoàn thành | Gaussian Blur, Canny, Sobel; đã chạy trên 1.000 ảnh thật. |
| Xây dựng vector đặc trưng hình dạng | Hoàn thành | `extract_features()` trả 152 chiều, cùng kích thước trên toàn bộ ảnh đã lập chỉ mục. |
| Chuẩn hóa vector | Hoàn thành | Các block histogram/density được chuẩn hóa; vector không zero có tổng L1 bằng 1. |
| Unit test | Hoàn thành | 44 Edge tests pass; toàn suite có một lỗi fixture dimension ngoài phạm vi Edge. |
| Xuất ảnh minh họa biên | Hoàn thành | `visualize_edges()` tạo montage, lưu file và có hình Corel thật trong tài liệu. |
| Mã nguồn độc lập bàn giao | Hoàn thành | Module chính và test độc lập nằm trong `src/features/edge.py` và `tests/test_edge.py`. |
| Giải thích thuật toán, tham số, đầu ra | Hoàn thành | Các mục 2–4 ở tài liệu này. |
| Tương thích giao diện chung | Một phần | Đã chạy build index và Edge search trên index 152D; fixture tích hợp trong `tests/test_core_pipeline.py` còn 128D. `src/retrieval/distance.py` vẫn đánh dấu stub, nên lượt search chỉ kiểm tra đường đi và kích thước, không xác nhận công thức Chi-square. |

## 4. Ví dụ trực quan hóa

Hình dưới được sinh bằng `visualize_edges()` từ ảnh thật `africans_0` sau khi gọi chung `preprocess_image()`. Sáu panel lần lượt thể hiện ảnh xám, Gaussian Blur, Canny, magnitude, orientation và mật độ biên 4×4.

![Visualization Edge trên ảnh Corel-1K africans_0](images/edge_visualization_corel_africans_0.png)

Orientation được tô màu theo góc; độ sáng biểu diễn magnitude. Panel density dùng heatmap và ghi giá trị mật độ từng ô.

## 5. Kiểm thử và kết quả thực tế

### Unit test

Lệnh đã chạy:

```bash
pytest tests/test_edge.py -v
```

Kết quả: **44 passed, 0 failed**. Test bao gồm Gaussian Blur, Canny, hướng Sobel, magnitude/orientation, histogram, mật độ không gian (một và nhiều vùng biên), kích thước/dtype/chuẩn hóa `extract_features()`, và visualization (render, lưu PNG, bảo toàn input, input/đuôi file không hợp lệ).

### Tích hợp `preprocessing`, `build_index`, `FeatureIndex` và `search`

`preprocess_image()` cung cấp ảnh grayscale `uint8`, `128×128`, đúng hợp đồng đầu vào Edge. `build_index.py` gom các đầu ra bằng `np.vstack` mà không đặt cố định chiều Edge; `search.py` cũng dùng ma trận Edge trong index để tính khoảng cách, không có hằng số chiều 128 trong logic tìm kiếm.

Đã chạy `build_feature_index()` với toàn bộ dataset, lưu index tạm, nạp lại bằng `FeatureIndex.load()` và tìm kiếm chế độ Edge. Index có `edge_features.shape == (1000, 152)`, dtype `float32`; Edge search trả đủ Top-5 và loại được ảnh truy vấn. Index tạm được tạo ngoài repository và tự dọn sau kiểm thử. Đây là xác nhận tương thích kích thước và luồng gọi; `distance.py` hiện là stub nên kết quả khoảng cách không đại diện cho Chi-square đã hoàn thiện.

LBP/Gabor vẫn là stub trong repository hiện tại; lượt chạy này xác nhận lập chỉ mục và tìm kiếm theo Edge trên ảnh thật, không dùng để đánh giá chế độ combined.

Không thể import `app.py` trong môi trường hiện tại vì `streamlit` chưa được cài (`ModuleNotFoundError`), dù package có trong `requirements.txt`. Output của `visualize_edges()` là mảng RGB `uint8`, phù hợp với lời gọi `st.image()` trong app; chạy app thực tế cần cài dependencies trước.

### Corel-1K thật

- Có 1.000 file ảnh `.jpg`, 10 danh mục, mỗi danh mục 100 ảnh.
- `metadata.csv` có 1.000 dòng; toàn bộ đường dẫn metadata tồn tại.
- Build index đã đọc/tiền xử lý được cả 1.000 ảnh; không phát sinh vector Edge zero trên tập này.
- Toàn bộ vector có 152 chiều, `float32`, hữu hạn, không âm; tổng L1 bằng 1.
- Đã kiểm tra riêng 10 ảnh đại diện (mỗi danh mục một ảnh); cả 10 histogram Edge khác nhau.
- Trong lượt đo ngày 2026-12-22, tiền xử lý và trích xuất Edge trên 1.000 ảnh mất **16,876 s** (trung bình **16,876 ms/ảnh**); build index cả Edge/LBP/Gabor mất **18,654 s**; Edge query/search Top-5 mất **35,902 ms**. Đây là một lần đo trên môi trường hiện tại, không phải benchmark cố định. Search chạy được về mặt kỹ thuật nhưng dùng `src/retrieval/distance.py` đang đánh dấu stub.

### Toàn bộ test suite

Lệnh đã chạy:

```bash
pytest -v
```

Kết quả: **52 passed, 1 failed, 2 skipped**.

- **FAIL:** `tests/test_core_pipeline.py::test_search_excludes_query_image_id_and_returns_top_k` tạo fixture `edge_features` kích thước `(5,128)`, trong khi `extract_features()` hiện trả 152 chiều. Lỗi thực tế: `Dimension mismatch: 152 vs 128`.
- **SKIP:** test hành vi LBP và Gabor đang skip vì hai module đó vẫn là stub.
- Các test Edge, preprocessing và các test còn lại đều pass.

Không sửa `tests/test_core_pipeline.py` vì fixture này thuộc phạm vi tích hợp của nhóm trưởng. Cần nhóm trưởng cập nhật fixture Edge để dùng `FEATURE_DIM` từ `src.features.edge` (hoặc hằng số dimension dùng chung), không giảm vector Edge về 128.

## 6. Đánh giá

**Điểm mạnh**

- Ghép hướng gradient cục bộ, vị trí mật độ biên và hướng gradient toàn cục.
- Kích thước vector cố định, L1-normalized, tương thích với truy vấn theo histogram.
- Gaussian Blur dùng chung trước Canny/Sobel; trong `extract_features()` Sobel chỉ tính một lần và edge map Canny được tái sử dụng để tạo density.
- Visualization dùng OpenCV/NumPy, trả RGB phù hợp với `st.image()` và có thể lưu ảnh.

**Hạn chế**

- Edge không mô tả màu sắc; các lớp chủ yếu phân biệt bằng màu có thể khó tìm tương tự chỉ bằng Edge.
- Ngưỡng Canny và các tham số hiện cố định; chưa được tối ưu theo đánh giá Precision/Recall/mAP.
- L1 normalization loại bỏ quy mô tuyệt đối của histogram; density được chuẩn hóa theo block trước khi ghép.
- Toàn suite chưa xanh do fixture test tích hợp 128D; LBP/Gabor và phép đo khoảng cách vẫn thuộc phần của các thành viên khác.

**Chi phí tính toán**

Với ảnh `128×128`, các bước blur, Canny, Sobel và histogram tuyến tính theo số pixel. Đo trên 1.000 ảnh cho thấy trung bình Edge khoảng 8,395 ms/ảnh trong lượt build trên máy hiện tại.

## 7. Hướng dẫn sử dụng

Cài môi trường theo dependency chung:

```bash
pip install -r requirements.txt
```

Trích xuất vector:

```python
from src.features.edge import extract_features
from src.preprocessing import preprocess_image

gray = preprocess_image("dataset/corel-1k/africans/0.jpg")
features = extract_features(gray)
print(features.shape)  # (152,)
print(features.dtype)  # float32
```

Tạo hình trực quan hóa và lưu file:

```python
from pathlib import Path

from src.features.edge import visualize_edges

report = visualize_edges(
    gray,
    save_path=Path("artifacts/edge_preview.png"),
)
print(report.shape, report.dtype)  # (580, 768, 3), uint8 RGB
```

Chạy Edge unit tests:

```bash
pytest tests/test_edge.py -v
```

Sau khi cập nhật fixture tích hợp theo 152 chiều, chạy toàn bộ suite:

```bash
pytest -v
```

## 8. Bàn giao Git

Các commit Edge trên branch `duong`:

| Commit | Nội dung |
|---|---|
| `00b72c0` | Gaussian Blur + Canny |
| `ea0d2d6` | Sobel Gradient |
| `ea91063` | Gradient Orientation Histogram |
| `82871a8` | Spatial Edge Density |
| `933e710` | Global Edge Histogram |
| `dee6394` | Complete Edge Feature Extraction |
| `9ff427e` | Edge Visualization |

File phụ trách chính:

- `src/features/edge.py`
- `tests/test_edge.py`

Tài liệu và hình minh họa bàn giao:

- `docs/EDGE.md`
- `docs/images/edge_visualization_corel_africans_0.png`

## 9. Kết luận nghiệm thu

Module Edge đã có phát hiện biên, vector đặc trưng chuẩn hóa 152 chiều, unit test và visualization; đã chạy được trên toàn bộ Corel-1K và tương thích với `build_index`/`search` khi index được tạo bằng dimension mới.

**Có thể bàn giao code Edge cho nhóm trưởng.** Điều kiện còn chờ để toàn dự án đạt suite xanh là nhóm trưởng cập nhật fixture 128 chiều trong `tests/test_core_pipeline.py`. Hai test stub của LBP/Gabor tiếp tục thuộc phạm vi các thành viên tương ứng.

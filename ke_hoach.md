# KẾ HOẠCH THỰC HIỆN ĐỀ TÀI CUỐI MÔN ĐA PHƯƠNG TIỆN

**Đề tài:** Xây dựng hệ thống tìm kiếm ảnh tương tự dựa trên đặc trưng hình dạng và kết cấu (Edge, LBP, Gabor Wavelets) bằng Python trên tập dữ liệu Corel-1K.

> **Nguyên tắc phân công bắt buộc:** Mỗi thành viên đều phải trực tiếp tham gia lập trình, có mã nguồn do mình phụ trách và bàn giao được phần code chạy thử. Không phân công thành viên chỉ tìm hiểu lý thuyết, thu thập tài liệu, làm slide hoặc viết báo cáo. Tài liệu báo cáo không nằm trong phạm vi phân công công việc ở kế hoạch này.

**Quy mô phân công:** 5 thành viên (1 nhóm trưởng và 4 thành viên).

## I. Mục tiêu và phạm vi hệ thống

### 1. Mục tiêu

Xây dựng một ứng dụng tìm kiếm ảnh tương tự theo nội dung (Content-Based Image Retrieval – CBIR). Người dùng cung cấp một ảnh truy vấn; hệ thống trích xuất đặc trưng, so sánh với đặc trưng ảnh trong tập dữ liệu **Corel-1K**, xếp hạng và trả về Top-K ảnh tương tự.

Hệ thống triển khai ba nhóm đặc trưng:

| Nhóm đặc trưng | Phương pháp | Vai trò |
|---|---|---|
| Hình dạng | Edge Detection | Mô tả đường biên, cấu trúc và hình dạng đối tượng. |
| Kết cấu | Local Binary Patterns (LBP) | Mô tả mẫu kết cấu cục bộ trên bề mặt ảnh. |
| Kết cấu | Gabor Wavelets / Gabor Filter Bank | Phân tích kết cấu theo nhiều hướng và tần số. |

### 2. Chức năng tối thiểu

1. Quản lý và đọc tập dữ liệu ảnh **Corel-1K** (1.000 ảnh, 10 danh mục, 100 ảnh/danh mục).
2. Tiền xử lý ảnh truy vấn và ảnh trong tập dữ liệu theo cùng một quy trình chuẩn (giữ tỷ lệ khung hình, không làm méo cấu trúc ảnh).
3. Trích xuất đặc trưng Edge, LBP và Gabor.
4. Lưu trữ và tái sử dụng vector đặc trưng của tập dữ liệu.
5. Tìm kiếm bằng từng phương pháp riêng lẻ.
6. Kết hợp ba nhóm đặc trưng để tìm kiếm.
7. Tính khoảng cách, chuẩn hóa thang đo, xếp hạng và trả về Top-K ảnh.
8. Có giao diện web (Streamlit) cho phép tải ảnh truy vấn, chọn phương pháp và xem kết quả.
9. Có chương trình đánh giá định lượng (`Precision@K`, `Recall@K`, `mAP`) và đo thời gian thực thi giữa các phương pháp.

### 3. Phạm vi không làm

- Không mở rộng sang Deep Learning hoặc huấn luyện mạng nơ-ron.
- Không tích hợp đặc trưng màu sắc (Color Histogram) để tập trung đánh giá đúng bản chất hình dạng và kết cấu.
- Không xây dựng hệ thống nhận diện hay phân loại đối tượng độc lập với mục tiêu tìm kiếm ảnh tương tự.
- Không yêu cầu triển khai cơ sở dữ liệu phức tạp; lưu metadata và vector đặc trưng bằng CSV và NumPy (`.npz`).
- Không phân công nhiệm vụ viết báo cáo trong kế hoạch này.

## II. Kiến trúc và luồng xử lý tổng thể

```text
                 TẬP DỮ LIỆU COREL-1K
                        |
                        v
                 TIỀN XỬ LÝ ẢNH
       (đọc ảnh, resize giữ tỷ lệ, grayscale)
                        |
          +-------------+-------------+
          |             |             |
          v             v             v
       EDGE            LBP          GABOR
   Đặc trưng hình   Đặc trưng kết   Đặc trưng kết
       dạng           cấu cục bộ      cấu đa hướng
          |             |             |
          +-------------+-------------+
                        |
                        v
             LƯU VECTOR ĐẶC TRƯNG (.npz)
                        |
                        v
                 ẢNH TRUY VẤN
                        |
                        v
                 TIỀN XỬ LÝ ẢNH
                        |
          +-------------+-------------+
          |             |             |
          v             v             v
       EDGE            LBP          GABOR
          |             |             |
          +-------------+-------------+
                        |
                        v
          TÍNH & CHUẨN HÓA KHOẢNG CÁCH
                        |
                        v
          KẾT HỢP / XẾP HẠNG TOP-K
                        |
                        v
              HIỂN THỊ KẾT QUẢ
```

**Luồng hoạt động cần phân biệt:**

- **Giai đoạn lập chỉ mục (Indexing - Offline):** Tiền xử lý và trích xuất đặc trưng cho toàn bộ 1.000 ảnh Corel-1K; lưu vector vào file `.npz` để tái sử dụng.
- **Giai đoạn truy vấn (Retrieval - Online):** Tiền xử lý ảnh người dùng tải lên; trích xuất đặc trưng; tính và chuẩn hóa khoảng cách với vector đã lưu; xếp hạng và hiển thị kết quả.

## III. Quy trình thực hiện theo giai đoạn

Mỗi giai đoạn phải có đầu ra kiểm tra được. Chỉ chuyển sang giai đoạn tiếp theo khi sản phẩm chính của giai đoạn trước đã chạy được.

### Giai đoạn 1. Thống nhất yêu cầu và thiết kế kỹ thuật

**Công việc:**

1. Chốt tập dữ liệu **Corel-1K** (10 lớp: Africa, Beach, Buildings, Buses, Dinosaurs, Elephants, Flowers, Horses, Mountains, Food).
2. Commit ngay thư mục `sample_images/` gồm 20 ảnh mẫu (2 ảnh/lớp) lên repo để các thành viên có thể lập trình và kiểm thử song song ngay lập tức.
3. Chốt quy trình tiền xử lý: kích thước chuẩn `128x128` (ưu tiên tốc độ cho Gabor), dùng kỹ thuật *center-crop* hoặc *letterbox padding* trước khi resize để không làm biến dạng hình dạng (Edge) và hướng vân (Gabor), chuyển sang ảnh xám (grayscale).
4. Chốt giao diện hàm của ba module trích xuất đặc trưng.
5. Chốt phương pháp đo khoảng cách, công thức chuẩn hóa Min-Max và cơ chế đánh giá (*Leave-one-out* hoặc chia 20% tập truy vấn).
6. Tạo repository Git và cấu trúc thư mục chung.

**Đầu ra:** sơ đồ kiến trúc, `sample_images/`, cấu trúc dự án, hợp đồng giao tiếp giữa các module.

### Giai đoạn 2. Chuẩn bị dữ liệu Corel-1K và lập trình tiền xử lý

**Công việc:**

1. Tổ chức 1.000 ảnh Corel-1K theo cấu trúc thư mục rõ ràng.
2. Viết script kiểm tra tự động để đảm bảo không có ảnh hỏng, sai định dạng hoặc không đọc được.
3. Tạo file `metadata.csv` chứa `image_id`, `filepath`, `category`.
4. Cài đặt module tiền xử lý thống nhất (đọc ảnh, giữ tỷ lệ khung hình, resize `128x128`, chuyển grayscale).
5. Đảm bảo ảnh truy vấn và ảnh trong tập dữ liệu gọi chung đúng một hàm tiền xử lý.

**Đầu ra:** dataset Corel-1K sạch, `metadata.csv`, `dataset_loader.py` và `preprocessing.py` chạy được.

### Giai đoạn 3. Lập trình ba module trích xuất đặc trưng

Ba module được phát triển song song, tuân thủ cùng một quy ước đầu vào/đầu ra:

```python
import numpy as np

def extract_features(image: np.ndarray) -> np.ndarray:
    """Nhận ảnh grayscale 128x128 đã tiền xử lý, trả về vector đặc trưng 1 chiều."""
    feature_vector = ...
    return np.asarray(feature_vector, dtype=np.float32).ravel()
```

#### 3.1. Edge – Đặc trưng hình dạng (`edge.py`)

1. Nhận ảnh grayscale đã tiền xử lý.
2. Phát hiện đường biên bằng Canny (hoặc Sobel kết hợp tính hướng gradient).
3. Xây dựng biểu diễn đặc trưng từ ảnh biên (ví dụ: histogram hướng biên hoặc chia lưới ảnh tính mật độ biên theo vùng).
4. Chuẩn hóa vector đặc trưng (L1 hoặc L2 normalization).

#### 3.2. LBP – Đặc trưng kết cấu cục bộ (`lbp.py`)

1. Nhận ảnh grayscale đã tiền xử lý.
2. Chọn bán kính $R$, số điểm lân cận $P$ và kiểu LBP (`uniform`).
3. Tính ảnh mã LBP và tạo histogram phân bố mã LBP.
4. Chuẩn hóa histogram để bất biến với kích thước vùng.

#### 3.3. Gabor – Đặc trưng kết cấu đa hướng (`gabor.py`)

1. Nhận ảnh grayscale đã tiền xử lý.
2. Khởi tạo ngân hàng bộ lọc Gabor (Gabor Filter Bank) với nhiều hướng và tần số (ví dụ: 4 tần số $\times$ 6 hướng = 24 bộ lọc).
3. Ưu tiên dùng `cv2.getGaborKernel` và `cv2.filter2D` của OpenCV để tối ưu tốc độ xử lý trên 1.000 ảnh.
4. Tính đặc trưng thống kê (trung bình $\mu$ và độ lệch chuẩn $\sigma$) từ đáp ứng lọc, ghép và chuẩn hóa vector.

**Yêu cầu tự kiểm tra:** Đầu ra không rỗng, không chứa `NaN`/`Inf`, kích thước vector cố định trên mọi ảnh.

### Giai đoạn 4. Lập chỉ mục và xây dựng bộ máy tìm kiếm

**Công việc:**

1. Duyệt toàn bộ 1.000 ảnh Corel-1K, trích xuất đồng thời Edge, LBP, Gabor và lưu vào `artifacts/features.npz`.
2. Xây dựng hàm tính khoảng cách khởi đầu:
   - **Edge / LBP (dạng histogram):** Chi-square Distance.
   - **Gabor (vector thống kê):** Euclidean Distance hoặc Cosine Distance.
3. Chuẩn hóa từng vector khoảng cách về đoạn $[0, 1]$ bằng **Min-Max Normalization** trước khi kết hợp:

$$
D_{norm} = \frac{D - \min(D)}{\max(D) - \min(D) + \epsilon}
$$

4. Kết hợp ba đặc trưng theo công thức trọng số:

$$
D_{total} = \alpha D_{Edge\_norm} + \beta D_{LBP\_norm} + \gamma D_{Gabor\_norm}
$$

Trong đó $\alpha + \beta + \gamma = 1$. Bắt đầu với trọng số bằng nhau ($\alpha = \beta = \gamma = \frac{1}{3}$), sau đó tinh chỉnh dựa trên kết quả thực nghiệm.

5. Xếp hạng tăng dần theo khoảng cách, loại chính ảnh truy vấn (nếu ảnh thuộc tập dữ liệu) và trả về Top-K.

**Đầu ra:** `build_index.py`, `distance.py`, `fusion.py`, `search.py`.

### Giai đoạn 5. Lập trình giao diện (`app.py`)

**Chức năng (sử dụng Streamlit):**

1. Tải ảnh truy vấn từ máy tính hoặc chọn nhanh từ danh sách ảnh mẫu.
2. Chọn chế độ tìm kiếm: Edge, LBP, Gabor hoặc Kết hợp (cho phép chỉnh thanh trượt trọng số $\alpha, \beta, \gamma$).
3. Chọn số lượng kết quả Top-K (ví dụ: 5, 10, 20).
4. Hiển thị ảnh truy vấn, danh sách Top-K ảnh kết quả, nhãn danh mục và điểm khoảng cách.
5. Xử lý lỗi và thông báo rõ khi ảnh đầu vào không hợp lệ hoặc chưa chạy lập chỉ mục.

> **Mẹo triển khai song song:** Nhóm trưởng tạo sẵn các hàm giả (trả về vector ngẫu nhiên đúng kích thước) để dựng trước khung `build_index.py`, `search.py` và `app.py`, tránh bị dồn việc khi chờ các thành viên nộp module đặc trưng.

### Giai đoạn 6. Kiểm thử, đánh giá định lượng và thực nghiệm

**Cơ chế đánh giá:**

- Dùng cơ chế **Leave-one-out** trên tập Corel-1K (hoặc trích 20% mỗi lớp = 200 ảnh làm tập truy vấn, 800 ảnh làm cơ sở dữ liệu).
- Quy ước ground truth: ảnh kết quả có cùng nhãn danh mục Corel-1K với ảnh truy vấn được tính là ảnh liên quan.

**Chỉ số đo lường:**

- `Precision@K` (với $K \in \{5, 10, 20\}$).
- `Recall@K`.
- `mAP` (Mean Average Precision).
- Thời gian lập chỉ mục toàn bộ 1.000 ảnh và thời gian trung bình cho 1 truy vấn.

**Đầu ra:** `metrics.py`, `evaluate.py`, bảng số liệu và biểu đồ so sánh.

### Giai đoạn 7. Tích hợp, nghiệm thu và chuẩn bị trình diễn

1. Hợp nhất toàn bộ nhánh code vào `main`.
2. Đóng gói thư viện trong `requirements.txt` và chạy thử lại từ đầu trên một môi trường sạch.
3. Diễn tập quy trình demo thực tế từ tải ảnh, tìm kiếm đơn lẻ/kết hợp đến trình bày số liệu đánh giá.

## IV. Phân công nhiệm vụ – nhóm 5 người

> **Yêu cầu bắt buộc:** Cột “Code phải tự viết/bàn giao” là tiêu chí nghiệm thu cá nhân. Nhóm trưởng phụ trách trục xương sống từ đầu đến cuối; 4 thành viên chia đều khối lượng công việc và mỗi người có module code độc lập.

| Thành viên | Vai trò | Nhiệm vụ lập trình chính | Code phải tự viết/bàn giao |
|---|---|---|---|
| **Bạn – Nhóm trưởng** | Tiền xử lý, Lập chỉ mục, Tìm kiếm & Giao diện | Đọc dữ liệu Corel-1K và viết tiền xử lý dùng chung; lập chỉ mục lưu vector; kết hợp đặc trưng và xếp hạng Top-K; xây dựng giao diện Streamlit; quản lý Git và tích hợp toàn hệ thống. | `dataset_loader.py`, `preprocessing.py`, `build_index.py`, `fusion.py`, `search.py`, `app.py`. |
| **Thành viên 2** | Đặc trưng hình dạng Edge | Cài đặt phát hiện biên, xây dựng và chuẩn hóa vector đặc trưng hình dạng; viết unit test và xuất ảnh minh họa biên. | `edge.py`, `test_edge.py`. |
| **Thành viên 3** | Đặc trưng kết cấu LBP | Cài đặt LBP (chọn tham số $P, R$), tạo và chuẩn hóa histogram; viết unit test và xuất ảnh LBP/histogram mẫu. | `lbp.py`, `test_lbp.py`. |
| **Thành viên 4** | Đặc trưng kết cấu Gabor | Cài đặt ngân hàng bộ lọc Gabor tối ưu tốc độ bằng OpenCV, trích xuất đặc trưng thống kê; viết unit test kiểm tra tốc độ và kích thước vector. | `gabor.py`, `test_gabor.py`. |
| **Thành viên 5** | Phép đo khoảng cách & Đánh giá | Cài đặt các hàm tính khoảng cách (Chi-square, Euclidean, Cosine); viết module tính `Precision@K`, `Recall@K`, `mAP`, đo thời gian truy vấn và xuất bảng so sánh 4 chế độ tìm kiếm. | `distance.py`, `metrics.py`, `evaluate.py`. |

### Trách nhiệm chung của tất cả thành viên

- Tự viết unit test hoặc ví dụ chạy được cho module mình phụ trách.
- Commit code thường xuyên lên nhánh Git riêng và tạo Pull Request.
- Giải thích được nguyên lý thuật toán, tham số và kết quả đầu ra của phần code mình viết.
- Tham gia sửa lỗi tích hợp và kiểm thử toàn hệ thống.

## V. Cấu trúc mã nguồn đề xuất

```text
Image-Retrieval-System/
│
├── dataset/
│   ├── corel-1k/
│   ├── sample_images/
│   └── metadata.csv
│
├── artifacts/
│   └── features.npz
│
├── src/
│   ├── preprocessing.py
│   ├── dataset_loader.py
│   ├── build_index.py
│   │
│   ├── features/
│   │   ├── edge.py
│   │   ├── lbp.py
│   │   └── gabor.py
│   │
│   ├── retrieval/
│   │   ├── distance.py
│   │   ├── fusion.py
│   │   └── search.py
│   │
│   └── evaluation/
│       ├── metrics.py
│       └── evaluate.py
│
├── tests/
│   ├── test_edge.py
│   ├── test_lbp.py
│   └── test_gabor.py
│
├── app.py
├── requirements.txt
└── README.md
```

## VI. Quy trình phối hợp bằng Git

### 1. Nhánh làm việc

```text
main
├── feature/core-pipeline-ui   (Nhóm trưởng)
├── feature/edge               (Thành viên 2)
├── feature/lbp                (Thành viên 3)
├── feature/gabor              (Thành viên 4)
└── feature/distance-eval      (Thành viên 5)
```

### 2. Quy tắc bàn giao và merge

1. Mỗi thành viên phát triển trên nhánh riêng, tự chạy `pytest` (hoặc script test) trước khi tạo Pull Request.
2. Nhóm trưởng review code, kiểm tra chữ ký hàm và chạy thử thực tế trước khi merge vào `main`.
3. Không nghiệm thu chỉ dựa trên ảnh chụp màn hình hoặc xác nhận miệng.

## VII. Tiêu chí nghiệm thu

### 1. Nghiệm thu cá nhân

| Tiêu chí | Yêu cầu đạt |
|---|---|
| Có code riêng | Có file/module xác định rõ ràng do cá nhân tự viết. |
| Chạy được | Thực thi không lỗi trên môi trường chung (`requirements.txt`) và tập Corel-1K. |
| Đúng giao diện | Tuân thủ đúng chữ ký hàm, kiểu dữ liệu `np.float32` 1 chiều, không `NaN`/`Inf`. |
| Có kiểm thử | Có file test chạy độc lập chứng minh module hoạt động đúng. |
| Hiểu phần mình làm | Giải thích được thuật toán, tham số và giới hạn của phương pháp. |

### 2. Nghiệm thu toàn hệ thống

- [ ] Tập Corel-1K (1.000 ảnh) và `metadata.csv` được đọc và tiền xử lý nhất quán (`128x128`, giữ tỷ lệ, grayscale).
- [ ] Ba module Edge, LBP, Gabor trả về vector đặc trưng hợp lệ, kích thước cố định.
- [ ] Toàn bộ vector đặc trưng được lập chỉ mục và lưu thành công vào `features.npz`.
- [ ] Tìm kiếm riêng lẻ (Edge, LBP, Gabor) và tìm kiếm kết hợp hoạt động chính xác.
- [ ] Khoảng cách được chuẩn hóa Min-Max trước khi cộng trọng số.
- [ ] Giao diện Streamlit chạy ổn định, xử lý được ảnh lỗi và hiển thị đúng Top-K.
- [ ] Có kết quả đo `Precision@K`, `Recall@K`, `mAP` và thời gian thực thi có thể tái lập.
- [ ] Ứng dụng chạy được từ đầu trên môi trường sạch theo hướng dẫn trong `README.md`.

## VIII. Rủi ro kỹ thuật cần theo dõi

| Rủi ro | Hậu quả | Cách xử lý |
|---|---|---|
| Resize kéo giãn ảnh chữ nhật thành hình vuông | Méo hình dạng (Edge) và sai hướng vân (Gabor) | Dùng *center-crop* hoặc *letterbox padding* trước khi resize về `128x128`. |
| Tốc độ trích xuất Gabor chậm | Lập chỉ mục 1.000 ảnh mất nhiều thời gian | Dùng `cv2.filter2D` của OpenCV và giữ kích thước ảnh `128x128`. |
| Không có đặc trưng màu trên Corel-1K | Một số lớp phân biệt bằng màu (như Hoa, Biển) có độ chính xác thấp hơn lớp có hình dạng rõ (Xe buýt, Khủng long) | Ghi nhận rõ trong phần phân tích kết quả thực nghiệm để làm nổi bật điểm mạnh/yếu của Edge, LBP, Gabor. |
| Khoảng cách khác thang đo | Một đặc trưng lấn át khi kết hợp | Áp dụng Min-Max Normalization trên vector khoảng cách của từng truy vấn. |
| Lệch môi trường giữa các máy | Tích hợp thất bại | Chốt phiên bản thư viện trong `requirements.txt` và dùng chung `sample_images/` để test sớm. |
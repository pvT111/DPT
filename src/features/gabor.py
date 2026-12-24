"""TV4 – Đặc trưng kết cấu Gabor Wavelets đa tỉ lệ, đa hướng."""

import cv2
import numpy as np

from src.preprocessing import TARGET_SIZE

IS_STUB = False
# Bước sóng λ tính bằng pixel. λ nhỏ ứng với vân dày, tần số không gian bằng 1/λ.
WAVELENGTHS = (4, 6, 8, 12)
N_ORIENTATIONS = 6
GRID_SIZE = 4
# 4 bước sóng × 6 góc × 2 thống kê (mean, std) = 48 giá trị cho mỗi vùng.
GLOBAL_DIM = 2 * len(WAVELENGTHS) * N_ORIENTATIONS
# 1 toàn ảnh + 16 ô tạo thành (1 + 16) × 48 = 816 chiều.
FEATURE_DIM = GLOBAL_DIM * (1 + GRID_SIZE ** 2)

# Hằng số cấu hình cho ảnh minh họa hướng vân Gabor (512x512, lưới vẽ 16x16 ô)
VIS_SIZE = 512
VIS_GRID_SIZE = 16
VIS_INPUT_BLOCK = TARGET_SIZE[0] // VIS_GRID_SIZE  # 8 pixel gốc mỗi ô vẽ
VIS_CELL_PIXELS = VIS_SIZE // VIS_GRID_SIZE        # 32 pixel hiển thị mỗi ô vẽ
VIS_MAX_STROKES = 64
VIS_LINE_RADIUS = 14
VIS_MIN_GAP = 1e-6


def _build_filter_bank():
    """Tạo một lần, theo thứ tự bước sóng trước, góc sau."""
    kernels = []
    for wavelength in WAVELENGTHS:
        # σ điều khiển độ rộng cửa sổ Gaussian. Vân thưa cần vùng quan sát rộng hơn.
        sigma = 0.5 * wavelength
        # Lấy khoảng 3σ về mỗi phía và thêm pixel tâm để kernel có kích thước lẻ.
        size = 2 * int(3 * sigma) + 1
        for index in range(N_ORIENTATIONS):
            # Góc pháp tuyến 0°, 30°, …, 150°. Với pha 0, quay thêm 180° cho cùng bộ lọc.
            theta = index * np.pi / N_ORIENTATIONS
            # OpenCV tạo sóng cos nhân với cửa sổ Gaussian. γ = 1 cho cửa sổ tròn, ψ = 0 là pha ban đầu.
            kernel = cv2.getGaborKernel(
                (size, size), sigma, theta, wavelength, 1.0, 0.0, ktype=cv2.CV_32F
            )
            # Trừ trung bình để tổng hệ số gần 0, giúp vùng sáng đều có phản hồi gần 0.
            kernel -= kernel.mean()
            # Chuẩn L2 bằng 1 giúp so sánh phản hồi của các kernel lớn nhỏ khác nhau.
            kernel /= np.linalg.norm(kernel)
            kernel.setflags(write=False)
            kernels.append(kernel)
    return tuple(kernels)


_FILTER_BANK = _build_filter_bank()


def _magnitudes(image: np.ndarray):
    """Dùng chung 24 bản đồ phản hồi cho trích xuất và minh họa."""
    if not isinstance(image, np.ndarray) or image.shape != TARGET_SIZE:
        raise ValueError(f"Expected a {TARGET_SIZE[0]}x{TARGET_SIZE[1]} grayscale image.")
    if image.dtype.kind not in "uif" or not np.isfinite(image).all():
        raise ValueError("Expected finite real pixel values.")

    # Co thang trước khi lọc để tránh tràn và giảm sai số trên nền phẳng.
    pixels = image.astype(np.float64)
    scale = np.max(np.abs(pixels))
    if scale:
        pixels /= scale
    # Đưa mức xám trung bình về 0 để giảm ảnh hưởng của độ sáng nền.
    pixels -= pixels.mean()
    pixels = pixels.astype(np.float32)

    for kernel in _FILTER_BANK:
        # Giữ cả phản hồi âm và dương bằng float32. Phản chiếu ở mép để tránh tạo viền đen giả.
        response = cv2.filter2D(pixels, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT_101)
        # Hai vùng có độ tương phản đảo nhau có thể cho phản hồi trái dấu. Lấy độ lớn trước khi tính trung bình.
        yield np.abs(response)


def gabor_response_map(image: np.ndarray) -> np.ndarray:
    """Ảnh xám minh họa phản hồi mạnh nhất tại mỗi pixel qua 24 bộ lọc."""
    peak = np.zeros(TARGET_SIZE, dtype=np.float32)
    for magnitude in _magnitudes(image):
        np.maximum(peak, magnitude, out=peak)

    # Chỉ co thang để hiển thị. Ảnh phẳng giữ nguyên màu đen.
    maximum = peak.max()
    if maximum > 0:
        peak /= maximum
    return np.rint(peak * 255).astype(np.uint8)


def visualize_gabor(image: np.ndarray) -> np.ndarray:
    """Vẽ hướng vân trội trên ảnh xám chuẩn, trả ảnh RGB uint8."""
    # Gộp đáp ứng của từng hướng theo ô 8×8 và lấy trung bình các bước sóng.
    # Lưới 16×16 ô này chỉ dùng để vẽ. Vector tìm kiếm dùng lưới 4×4 trong extract_features.
    cells = np.stack([
        m.reshape(VIS_GRID_SIZE, VIS_INPUT_BLOCK, VIS_GRID_SIZE, VIS_INPUT_BLOCK).mean(axis=(1, 3))
        for m in _magnitudes(image)
    ])
    gray_u8 = np.clip(image, 0, 255).astype(np.uint8)
    canvas = cv2.cvtColor(cv2.resize(gray_u8, (VIS_SIZE, VIS_SIZE)), cv2.COLOR_GRAY2RGB)
    scores = cells.reshape(len(WAVELENGTHS), N_ORIENTATIONS, VIS_GRID_SIZE, VIS_GRID_SIZE).mean(axis=0)
    ranked = np.sort(scores, axis=0)
    # Chênh lệch giữa hai hướng mạnh nhất càng lớn thì hướng trội càng rõ. Chọn tối đa VIS_MAX_STROKES ô.
    gap = ranked[-1] - ranked[-2]
    half_cell = VIS_CELL_PIXELS // 2
    for pos in np.argsort(gap.ravel())[-VIS_MAX_STROKES:]:
        y, x = divmod(int(pos), VIS_GRID_SIZE)
        if gap[y, x] <= VIS_MIN_GAP:
            continue
        j = int(scores[:, y, x].argmax())
        # Hướng vân vuông góc với pháp tuyến theta của kernel.
        theta = j * np.pi / N_ORIENTATIONS
        dx, dy = round(-VIS_LINE_RADIUS * np.sin(theta)), round(VIS_LINE_RADIUS * np.cos(theta))
        cx, cy = VIS_CELL_PIXELS * x + half_cell, VIS_CELL_PIXELS * y + half_cell
        # j = 0 ứng với vân dọc (xanh), j = 3 là vân ngang (hồng), còn lại là vân chéo (vàng).
        color = {0: (64, 245, 255), 3: (255, 103, 177)}.get(j, (255, 202, 80))
        for rgb, width in (((0, 0, 0), 6), (color, 3)):
            cv2.line(canvas, (cx - dx, cy - dy), (cx + dx, cy + dy), rgb, width, cv2.LINE_AA)
    return canvas


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    # Ảnh phẳng có thể tạo vector toàn 0. Giữ nguyên để tránh chia cho 0.
    return vector / norm if norm else vector


def extract_features(image: np.ndarray) -> np.ndarray:
    """Ghép 48 giá trị toàn ảnh với 16 × 48 giá trị theo vùng, trọng số 50/50."""
    global_stats = np.empty(GLOBAL_DIM, dtype=np.float32)
    local_stats = np.empty((GRID_SIZE, GRID_SIZE, GLOBAL_DIM), dtype=np.float32)
    for i, magnitude in enumerate(_magnitudes(image)):
        # Lọc trên toàn ảnh trước khi chia ô để tránh tạo biên giả.
        side = magnitude.shape[0] // GRID_SIZE
        # Bốn trục lần lượt là hàng ô, hàng pixel trong ô, cột ô, cột pixel trong ô (4, 32, 4, 32).
        cells = magnitude.reshape(GRID_SIZE, side, GRID_SIZE, side)
        # Bộ lọc i lưu hai số liên tiếp. Mean đo mức phản hồi trung bình, std đo độ biến thiên trên ảnh.
        global_stats[2*i:2*i+2] = magnitude.mean(), magnitude.std()
        # Lấy thống kê trên trục 1 và 3 để gộp 32×32 pixel trong từng ô, giữ lại vị trí 4×4.
        local_stats[:, :, 2*i] = cells.mean(axis=(1, 3))
        local_stats[:, :, 2*i+1] = cells.std(axis=(1, 3))

    # Ghép 48 số toàn ảnh trước, rồi 768 số theo từng hàng ô. Khi cả hai khối khác 0,
    # chuẩn hóa riêng rồi chuẩn hóa chung cho mỗi khối bình phương chuẩn bằng 1/2.
    return _unit(np.concatenate((_unit(global_stats), _unit(local_stats.ravel()))))

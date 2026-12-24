"""Giao diện web tìm kiếm ảnh tương tự (CBIR) trên tập Corel-1K (Tài - Nhóm trưởng)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src.build_index import DEFAULT_INDEX_PATH, build_feature_index
from src.dataset_loader import (
    DEFAULT_SAMPLE_DIR,
    PROJECT_ROOT,
    list_sample_images,
    resolve_image_path,
)
from src.features.edge import compute_edge_map
from src.features.gabor import VIS_MAX_STROKES, gabor_response_map, visualize_gabor
from src.features.lbp import compute_lbp_map
from src.preprocessing import TARGET_SIZE, preprocess_image
from src.retrieval.fusion import DEFAULT_TOP_K_OPTIONS, DEFAULT_WEIGHTS, normalize_weights
from src.retrieval.search import FeatureIndex, search_similar

MODE_OPTIONS = {
    "Kết hợp (Edge + LBP + Gabor)": "combined",
    "Edge (Đặc trưng hình dạng)": "edge",
    "LBP (Kết cấu cục bộ)": "lbp",
    "Gabor (Kết cấu đa hướng)": "gabor",
}

THUMB_SIZE = (240, 180)
QUERY_PREVIEW_SIZE = (280, 210)
RESULTS_PER_ROW = 5
DEFAULT_SLIDER_WEIGHTS = (0.34, 0.33, 0.33)
WEIGHT_SLIDER_STEP = 0.02

st.set_page_config(
    page_title="CBIR Corel-1K | Edge · LBP · Gabor",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource
def get_feature_index(index_path: str, modified_ns: int) -> FeatureIndex:
    """Nạp tệp chỉ mục .npz một lần và tự động cập nhật khi tệp thay đổi."""
    return FeatureIndex.load(index_path)


def _fit_thumbnail(img: Image.Image | np.ndarray, size: tuple[int, int] = THUMB_SIZE) -> Image.Image:
    """Cắt-fit ảnh về cùng tỷ lệ khung hình để các thẻ kết quả thẳng hàng."""
    pil_img = Image.fromarray(img) if isinstance(img, np.ndarray) else img
    return ImageOps.fit(pil_img.convert("RGB"), size, method=Image.Resampling.LANCZOS)


def _lbp_preview(gray_128: np.ndarray) -> np.ndarray:
    """Chuẩn hóa bản đồ mã LBP về dải [0, 255] uint8 để hiển thị trực quan."""
    lbp_map = compute_lbp_map(gray_128)
    max_val = max(1.0, float(np.max(lbp_map)))
    return np.clip((lbp_map / max_val) * 255.0, 0, 255).astype(np.uint8)


def _ensure_index() -> FeatureIndex:
    """Kiểm tra và nạp chỉ mục Corel-1K, gợi ý khởi tạo nếu chưa có."""
    if not DEFAULT_INDEX_PATH.is_file():
        st.warning(
            f"Chưa tìm thấy tệp chỉ mục `{DEFAULT_INDEX_PATH.relative_to(PROJECT_ROOT)}`. "
            "Chạy `python -m src.build_index` hoặc bấm nút bên dưới để trích xuất đặc trưng."
        )
        if st.button("Khởi tạo chỉ mục Corel-1K ngay", type="primary"):
            with st.spinner("Đang tiền xử lý và trích xuất đặc trưng cho 1.000 ảnh..."):
                summary = build_feature_index()
            st.success(f"Đã lập chỉ mục {summary['num_images']} ảnh trong {summary['indexing_time_sec']:.2f}s.")
            st.rerun()
        st.stop()

    try:
        return get_feature_index(str(DEFAULT_INDEX_PATH), DEFAULT_INDEX_PATH.stat().st_mtime_ns)
    except Exception as exc:
        st.error(f"Không thể nạp tệp chỉ mục `{DEFAULT_INDEX_PATH}`: {exc}")
        st.stop()


def _render_controls() -> tuple[str, int, tuple[float, float, float], bool, bool]:
    """Hiển thị cấu hình tìm kiếm dùng chung ngay trong tab Tìm kiếm."""
    with st.container(border=True):
        c1, c2, c3 = st.columns([2.0, 1.4, 1.4], gap="medium")
        mode_label = c1.selectbox("Phương pháp đặc trưng", list(MODE_OPTIONS.keys()), index=0)
        mode = MODE_OPTIONS[mode_label]
        top_k = c2.select_slider(
            "Số kết quả dùng chung (Top-K)",
            options=list(DEFAULT_TOP_K_OPTIONS),
            value=DEFAULT_TOP_K_OPTIONS[1],
        )
        with c3:
            show_vis = st.checkbox("Xem bước tiền xử lý & đặc trưng", value=True)
            show_gabor = mode == "gabor" and st.checkbox("Vẽ hướng vân Gabor lên kết quả")

        alpha, beta, gamma = DEFAULT_WEIGHTS
        if mode == "combined":
            w1, w2, w3 = st.columns(3, gap="medium")
            raw_a = w1.slider("α (Edge – Hình dạng)", 0.0, 1.0, DEFAULT_SLIDER_WEIGHTS[0], WEIGHT_SLIDER_STEP)
            raw_b = w2.slider("β (LBP – Kết cấu cục bộ)", 0.0, 1.0, DEFAULT_SLIDER_WEIGHTS[1], WEIGHT_SLIDER_STEP)
            raw_g = w3.slider("γ (Gabor – Đa hướng)", 0.0, 1.0, DEFAULT_SLIDER_WEIGHTS[2], WEIGHT_SLIDER_STEP)
            if raw_a + raw_b + raw_g <= 1e-12:
                st.error("Tổng 3 trọng số phải lớn hơn 0.")
                st.stop()
            alpha, beta, gamma = normalize_weights(raw_a, raw_b, raw_g)
            st.caption(f"Trọng số chuẩn hóa: α = {alpha:.2f} · β = {beta:.2f} · γ = {gamma:.2f}")
        elif show_gabor:
            st.caption(f"Hướng vân Gabor: Xanh (dọc) · Vàng (chéo) · Hồng (ngang), tối đa {VIS_MAX_STROKES} nét.")

    return mode, top_k, (alpha, beta, gamma), show_vis, show_gabor


def _select_query_image() -> tuple[object | None, Image.Image | None, str | None, str]:
    """Cho phép chọn từ ảnh mẫu hoặc tải ảnh lên từ máy tính."""
    source_choice = st.radio(
        "Nguồn ảnh truy vấn",
        ["Ảnh mẫu (sample_images)", "Tải ảnh từ máy"],
        horizontal=True,
    )

    if source_choice == "Ảnh mẫu (sample_images)":
        samples = list_sample_images(DEFAULT_SAMPLE_DIR)
        if not samples:
            st.error("Thư mục `dataset/sample_images/` đang trống.")
            return None, None, None, ""
        categories = sorted({s["category"] for s in samples})
        sel_cat = st.selectbox("Danh mục", categories)
        cat_samples = [s for s in samples if s["category"] == sel_cat]
        sel_item = st.selectbox(
            "Ảnh mẫu",
            cat_samples,
            format_func=lambda item: f"{item['image_id']} ({Path(item['filepath']).name})",
        )
        img_path = resolve_image_path(sel_item["filepath"])
        return (
            img_path,
            Image.open(img_path).convert("RGB"),
            sel_item["image_id"],
            f"{sel_item['image_id']} · Lớp: {sel_item['category']}",
        )

    uploaded = st.file_uploader("Chọn tệp ảnh", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if uploaded is None:
        return None, None, None, ""
    try:
        return uploaded.getvalue(), Image.open(uploaded).convert("RGB"), None, f"Tải lên: {uploaded.name}"
    except Exception as exc:
        st.error(f"Tệp ảnh không hợp lệ hoặc bị hỏng: {exc}")
        return None, None, None, ""


def _render_feature_previews(gray_128: np.ndarray, mode: str) -> None:
    """Hiển thị bước tiền xử lý chuẩn và riêng đặc trưng của chế độ đang chọn."""
    size_label = f"{TARGET_SIZE[0]}×{TARGET_SIZE[1]}"
    panels: list[tuple[str, np.ndarray]] = [(f"Tiền xử lý {size_label} (Gray)", gray_128)]
    if mode in ("edge", "combined"):
        panels.append(("Biên Canny (Edge)", compute_edge_map(gray_128)))
    if mode in ("lbp", "combined"):
        panels.append(("Mã kết cấu (LBP)", _lbp_preview(gray_128)))
    if mode in ("gabor", "combined"):
        panels.append(("Gabor Response Map", gabor_response_map(gray_128)))

    with st.expander(f"Bước tiền xử lý & đặc trưng đang chọn ({size_label})", expanded=True):
        cols = st.columns(4, gap="medium")
        for col, (caption, img) in zip(cols, panels):
            col.image(img, caption=caption, width="stretch")


def _render_results(results: list[dict[str, object]], show_gabor: bool) -> None:
    """Hiển thị lưới Top-K kết quả đồng đều bằng container chuẩn Streamlit."""
    for start_idx in range(0, len(results), RESULTS_PER_ROW):
        cols = st.columns(RESULTS_PER_ROW, gap="small")
        for col, item in zip(cols, results[start_idx : start_idx + RESULTS_PER_ROW]):
            with col, st.container(border=True):
                res_path = resolve_image_path(str(item["filepath"]))
                if res_path.is_file():
                    if show_gabor:
                        thumb = _fit_thumbnail(visualize_gabor(preprocess_image(res_path)))
                    else:
                        with Image.open(res_path) as im:
                            thumb = _fit_thumbnail(im)
                    st.image(thumb, width="stretch")

                st.markdown(f"**#{item['rank']}** · :blue[{item['category']}]")
                st.markdown(
                    f"`{item['image_id']}`  \n"
                    f"KC: **{float(item['distance']):.4f}** · **{float(item['similarity']) * 100:.1f}%**"
                )


def main() -> None:
    index = _ensure_index()
    st.title("Tìm kiếm Ảnh Tương tự (CBIR) – Corel-1K")
    st.caption(
        f"Chỉ mục {len(index)} ảnh ({TARGET_SIZE[0]}×{TARGET_SIZE[1]}) · "
        f"Edge ({index.edge_features.shape[1]}D) · "
        f"LBP ({index.lbp_features.shape[1]}D) · "
        f"Gabor ({index.gabor_features.shape[1]}D)"
    )

    tab_query, tab_eval = st.tabs(["🔎 Tìm kiếm ảnh", "📊 Đánh giá định lượng"])

    with tab_query:
        mode, top_k, weights, show_vis, show_gabor = _render_controls()

        input_col, preview_col = st.columns([1.2, 1.0], gap="large")
        with input_col:
            query_source, query_img, exclude_id, query_caption = _select_query_image()
        with preview_col:
            st.subheader("Ảnh truy vấn")
            query_preview = st.empty()
            if query_img is None:
                st.caption("Vui lòng chọn ảnh mẫu hoặc tải ảnh lên để tìm kiếm.")

        if query_source is not None:
            try:
                search_out = search_similar(
                    query_source=query_source,
                    index=index,
                    mode=mode,
                    top_k=top_k,
                    weights=weights,
                    exclude_image_id=exclude_id,
                )
            except Exception as exc:
                st.error(f"Lỗi khi xử lý truy vấn: {exc}")
                st.stop()

            preview_img = (
                visualize_gabor(search_out["preprocessed_image"])
                if show_gabor
                else _fit_thumbnail(query_img, size=QUERY_PREVIEW_SIZE)
            )
            query_preview.image(preview_img, caption=query_caption, width=QUERY_PREVIEW_SIZE[0])

            if show_vis:
                _render_feature_previews(search_out["preprocessed_image"], mode)

            st.subheader(f"Top-{search_out['top_k']} ảnh tương tự nhất ({search_out['query_time_ms']:.2f} ms)")
            _render_results(search_out["results"], show_gabor)

    with tab_eval:
        eval_csv = PROJECT_ROOT / "artifacts" / "eval_results.csv"
        chart_img = PROJECT_ROOT / "artifacts" / "eval_comparison.png"
        if eval_csv.is_file():
            st.subheader("Bảng so sánh các phương pháp (Corel-1K)")
            st.dataframe(pd.read_csv(eval_csv), width="stretch", hide_index=True)
            if chart_img.is_file():
                st.image(str(chart_img), caption="Biểu đồ so sánh hiệu năng", width="stretch")
        else:
            st.info(
                "Chưa có kết quả đánh giá. Chạy `python -m src.evaluation.evaluate` để hiển thị tại đây."
            )


if __name__ == "__main__":
    main()

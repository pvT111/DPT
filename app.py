"""Streamlit web interface for Content-Based Image Retrieval on Corel-1K (Tài - Nhóm trưởng)."""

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
from src.features import edge as edge_mod
from src.features import gabor as gabor_mod
from src.features import lbp as lbp_mod
from src.preprocessing import preprocess_image
from src.retrieval.fusion import normalize_weights
from src.retrieval.search import FeatureIndex, search_similar

MODE_OPTIONS = {
    "Kết hợp (Edge + LBP + Gabor)": "combined",
    "Edge (Đặc trưng hình dạng)": "edge",
    "LBP (Kết cấu cục bộ)": "lbp",
    "Gabor (Kết cấu đa hướng)": "gabor",
}

THUMB_SIZE = (240, 180)

st.set_page_config(
    page_title="CBIR Corel-1K | Edge · LBP · Gabor",
    page_icon="🔍",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 1.5rem;
    }
    .cbir-card {
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 8px;
        padding: 8px 10px;
        margin-top: 4px;
        margin-bottom: 10px;
        background-color: rgba(255, 255, 255, 0.02);
        min-height: 76px;
    }
    .cbir-card-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 6px;
        margin-bottom: 4px;
    }
    .cbir-badge {
        display: inline-block;
        padding: 1px 8px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background-color: #1f4e78;
        color: #ffffff;
    }
    .cbir-meta {
        font-size: 0.80rem;
        line-height: 1.35;
        opacity: 0.88;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_feature_index(index_path: str) -> FeatureIndex:
    """Load precomputed .npz feature index once per Streamlit server lifecycle."""
    return FeatureIndex.load(index_path)


def _fit_thumbnail(img: Image.Image | np.ndarray, size: tuple[int, int] = THUMB_SIZE) -> Image.Image:
    """Center-fit any image to a uniform thumbnail size so grid cards align evenly."""
    pil_img = Image.fromarray(img) if isinstance(img, np.ndarray) else img
    return ImageOps.fit(pil_img.convert("RGB"), size, method=Image.Resampling.LANCZOS)


def _render_feature_previews(gray_128: np.ndarray) -> None:
    """Render uniform 128x128 square visualizations for preprocessing and 3 feature types."""
    cols = st.columns(4, gap="medium")
    cols[0].image(gray_128, caption="Tiền xử lý 128×128 (Gray)", width="stretch")

    if hasattr(edge_mod, "compute_edge_map"):
        cols[1].image(edge_mod.compute_edge_map(gray_128), caption="Biên Canny (Edge)", width="stretch")
    else:
        cols[1].caption("Chưa có bản đồ Edge.")

    if hasattr(lbp_mod, "compute_lbp_map"):
        lbp_map = lbp_mod.compute_lbp_map(gray_128)
        max_val = max(1.0, float(np.max(lbp_map)))
        lbp_vis = np.clip((lbp_map / max_val) * 255.0, 0, 255).astype(np.uint8)
        cols[2].image(lbp_vis, caption="Mã kết cấu (LBP)", width="stretch")
    else:
        cols[2].caption("Chưa có bản đồ LBP.")

    if hasattr(gabor_mod, "visualize_gabor"):
        cols[3].image(gabor_mod.visualize_gabor(gray_128), caption="Hướng vân (Gabor)", width="stretch")
    else:
        cols[3].caption("Chưa có bản đồ Gabor.")


def main() -> None:
    st.title("Tìm kiếm Ảnh Tương tự (CBIR) – Corel-1K")
    st.caption("Edge (Hình dạng) · LBP (Kết cấu cục bộ) · Gabor Wavelets (Đa hướng) · Tiền xử lý 128×128")

    if not DEFAULT_INDEX_PATH.is_file():
        st.warning(
            f"Chưa tìm thấy file chỉ mục `{DEFAULT_INDEX_PATH.relative_to(PROJECT_ROOT)}`. "
            "Chạy `python -m src.build_index` hoặc bấm nút bên dưới để trích xuất đặc trưng."
        )
        if st.button("Khởi tạo chỉ mục Corel-1K ngay", type="primary"):
            with st.spinner("Đang tiền xử lý và trích xuất đặc trưng cho 1.000 ảnh..."):
                summary = build_feature_index()
            st.success(f"Đã lập chỉ mục {summary['num_images']} ảnh trong {summary['indexing_time_sec']:.2f}s.")
            st.rerun()
        st.stop()

    try:
        index = get_feature_index(str(DEFAULT_INDEX_PATH))
    except Exception as exc:
        st.error(f"Không thể nạp file chỉ mục `{DEFAULT_INDEX_PATH}`: {exc}")
        st.stop()

    with st.sidebar:
        st.header("Cấu hình tìm kiếm")
        mode_label = st.selectbox("Phương pháp đặc trưng", list(MODE_OPTIONS.keys()), index=0)
        mode = MODE_OPTIONS[mode_label]

        alpha, beta, gamma = 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
        if mode == "combined":
            st.subheader("Trọng số kết hợp")
            raw_a = st.slider("α (Edge – Hình dạng)", 0.0, 1.0, 0.34, 0.02)
            raw_b = st.slider("β (LBP – Kết cấu cục bộ)", 0.0, 1.0, 0.33, 0.02)
            raw_g = st.slider("γ (Gabor – Đa hướng)", 0.0, 1.0, 0.33, 0.02)
            if raw_a + raw_b + raw_g <= 1e-12:
                st.error("Tổng trọng số phải lớn hơn 0.")
                st.stop()
            alpha, beta, gamma = normalize_weights(raw_a, raw_b, raw_g)
            st.caption(f"Chuẩn hóa: α={alpha:.2f} · β={beta:.2f} · γ={gamma:.2f}")

        top_k = st.select_slider("Số kết quả (Top-K)", options=[5, 10, 20], value=10)
        show_gabor = mode == "gabor" and st.checkbox("Vẽ hướng vân Gabor lên kết quả")
        if show_gabor:
            st.caption("Xanh: dọc · Vàng: chéo · Hồng: ngang (tối đa 64 nét).")
        show_vis = st.checkbox("Xem trực quan 4 bước đặc trưng", value=True)

        st.divider()
        st.caption(
            f"**Chỉ mục:** {len(index)} ảnh\n\n"
            f"**Số chiều:** Edge `{index.edge_features.shape[1]}` · "
            f"LBP `{index.lbp_features.shape[1]}` · Gabor `{index.gabor_features.shape[1]}`"
        )

    tab_query, tab_eval = st.tabs(["🔎 Tìm kiếm ảnh", "📊 Đánh giá định lượng"])

    with tab_query:
        input_col, preview_col = st.columns([1.1, 1.3], gap="large")

        query_source = None
        query_display_img = None
        exclude_id: str | None = None
        query_caption = ""

        with input_col:
            source_choice = st.radio(
                "Nguồn ảnh truy vấn",
                ["Ảnh mẫu (sample_images)", "Tải ảnh từ máy"],
                horizontal=True,
            )

            if source_choice == "Ảnh mẫu (sample_images)":
                samples = list_sample_images(DEFAULT_SAMPLE_DIR)
                if not samples:
                    st.error("Thư mục `dataset/sample_images/` đang trống.")
                else:
                    categories = sorted({s["category"] for s in samples})
                    sel_cat = st.selectbox("Danh mục", categories)
                    cat_samples = [s for s in samples if s["category"] == sel_cat]
                    sel_item = st.selectbox(
                        "Ảnh mẫu",
                        cat_samples,
                        format_func=lambda item: f"{item['image_id']} ({Path(item['filepath']).name})",
                    )
                    img_path = resolve_image_path(sel_item["filepath"])
                    query_source = img_path
                    exclude_id = sel_item["image_id"]
                    query_display_img = Image.open(img_path).convert("RGB")
                    query_caption = f"{sel_item['image_id']} · Lớp: {sel_item['category']}"
            else:
                uploaded = st.file_uploader(
                    "Chọn tệp ảnh",
                    type=["jpg", "jpeg", "png", "bmp", "webp"],
                )
                if uploaded is not None:
                    try:
                        raw_bytes = uploaded.getvalue()
                        query_display_img = Image.open(uploaded).convert("RGB")
                        query_source = raw_bytes
                        query_caption = f"Tải lên: {uploaded.name}"
                    except Exception as exc:
                        st.error(f"Tệp ảnh không hợp lệ hoặc bị hỏng: {exc}")
                        query_source = None

        with preview_col:
            st.subheader("Ảnh truy vấn")
            query_preview = st.empty()
            if query_display_img is None:
                st.caption("Vui lòng chọn ảnh mẫu hoặc tải ảnh lên để tìm kiếm.")

        if query_source is not None:
            try:
                search_out = search_similar(
                    query_source=query_source,
                    index=index,
                    mode=mode,
                    top_k=top_k,
                    weights=(alpha, beta, gamma),
                    exclude_image_id=exclude_id,
                )
            except Exception as exc:
                st.error(f"Lỗi khi xử lý truy vấn: {exc}")
                st.stop()

            preview = (
                gabor_mod.visualize_gabor(search_out["preprocessed_image"])
                if show_gabor
                else _fit_thumbnail(query_display_img, size=(280, 210))
            )
            query_preview.image(preview, caption=query_caption, width=280)

            if show_vis:
                with st.expander("Trực quan tiền xử lý & đặc trưng (128×128)", expanded=True):
                    _render_feature_previews(search_out["preprocessed_image"])

            st.subheader(f"Top-{search_out['top_k']} ảnh tương tự nhất ({search_out['query_time_ms']:.2f} ms)")

            results = search_out["results"]
            if mode == "gabor":
                query_vec = gabor_mod.extract_features(search_out["preprocessed_image"])
                gabor_rows = dict(zip(index.image_ids, index.gabor_features))
                st.caption(
                    "Chế độ Gabor quy đổi theo khoảng cách Euclidean trên vector L2: "
                    "(1 − D / √2) × 100%."
                )

            cols_per_row = 5
            for start_idx in range(0, len(results), cols_per_row):
                cols = st.columns(cols_per_row, gap="small")
                for col, item in zip(cols, results[start_idx : start_idx + cols_per_row]):
                    with col:
                        distance = item["distance"]
                        similarity_text = f"{item['similarity'] * 100:.1f}%"
                        if mode == "gabor":
                            candidate = gabor_rows[item["image_id"]]
                            distance = float(np.linalg.norm(query_vec - candidate))
                            if not query_vec.any() or not candidate.any():
                                similarity_text = "Không đủ kết cấu"
                            else:
                                percent = 100 * max(0.0, 1 - distance / np.sqrt(2))
                                similarity_text = (
                                    f"{percent:.2f}%"
                                    if percent < 99.995 or distance == 0
                                    else "&gt;99.99%"
                                )

                        res_path = resolve_image_path(item["filepath"])
                        if res_path.is_file():
                            if show_gabor:
                                raw_vis = gabor_mod.visualize_gabor(preprocess_image(res_path))
                                thumb = _fit_thumbnail(raw_vis)
                            else:
                                with Image.open(res_path) as im:
                                    thumb = _fit_thumbnail(im)
                            st.image(thumb, width="stretch")

                        st.markdown(
                            f"<div class='cbir-card'>"
                            f"<div class='cbir-card-head'>"
                            f"<strong>#{item['rank']}</strong>"
                            f"<span class='cbir-badge'>{item['category']}</span>"
                            f"</div>"
                            f"<div class='cbir-meta'>"
                            f"<code>{item['image_id']}</code><br>"
                            f"KC: <b>{distance:.4f}</b> · <b>{similarity_text}</b>"
                            f"</div></div>",
                            unsafe_allow_html=True,
                        )

    with tab_eval:
        eval_csv = PROJECT_ROOT / "artifacts" / "eval_results.csv"
        chart_img = PROJECT_ROOT / "artifacts" / "eval_comparison.png"
        if eval_csv.is_file():
            st.subheader("Bảng so sánh các phương pháp (Corel-1K)")
            df_eval = pd.read_csv(eval_csv)
            st.dataframe(df_eval, width="stretch", hide_index=True)
            if chart_img.is_file():
                st.image(str(chart_img), caption="Biểu đồ so sánh hiệu năng", width="stretch")
        else:
            st.info(
                "Chưa có kết quả đánh giá từ Thành viên 5. "
                "Sau khi hoàn thiện `src/evaluation/evaluate.py`, chạy `python -m src.evaluation.evaluate` để hiển thị tại đây."
            )


if __name__ == "__main__":
    main()

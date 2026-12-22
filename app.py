"""Streamlit web interface for Content-Based Image Retrieval on Corel-1K (Tài - Nhóm trưởng)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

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
from src.retrieval import distance as dist_mod
from src.retrieval.fusion import normalize_weights
from src.retrieval.search import FeatureIndex, search_similar

MODE_OPTIONS = {
    "Kết hợp (Edge + LBP + Gabor)": "combined",
    "Edge (Đặc trưng hình dạng)": "edge",
    "LBP (Kết cấu cục bộ)": "lbp",
    "Gabor (Kết cấu đa hướng)": "gabor",
}

st.set_page_config(
    page_title="CBIR Corel-1K | Edge · LBP · Gabor",
    page_icon="🔍",
    layout="wide",
)

st.markdown(
    """
    <style>
    .cbir-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 10px;
        padding: 10px;
        margin-bottom: 12px;
        background-color: rgba(255, 255, 255, 0.02);
    }
    .cbir-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background-color: #1f4e78;
        color: #ffffff;
    }
    .cbir-meta {
        font-size: 0.82rem;
        opacity: 0.85;
        margin-top: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_feature_index(index_path: str) -> FeatureIndex:
    """Load precomputed .npz feature index once per Streamlit server lifecycle."""
    return FeatureIndex.load(index_path)


def _active_stubs() -> list[str]:
    """Check which team modules are still running in stub mode."""
    stubs: list[str] = []
    if getattr(edge_mod, "IS_STUB", False):
        stubs.append("Edge (Thành viên 2)")
    if getattr(lbp_mod, "IS_STUB", False):
        stubs.append("LBP (Thành viên 3)")
    if getattr(gabor_mod, "IS_STUB", False):
        stubs.append("Gabor (Thành viên 4)")
    if getattr(dist_mod, "IS_STUB", False):
        stubs.append("Distance (Thành viên 5)")
    return stubs


def main() -> None:
    st.title("Hệ thống Tìm kiếm Ảnh Tương tự (CBIR) – Corel-1K")
    st.caption(
        "Trích xuất đặc trưng hình dạng & kết cấu (Edge, LBP, Gabor Wavelets) • "
        "Tiền xử lý chuẩn 128×128 giữ tỷ lệ • Chuẩn hóa khoảng cách Min-Max"
    )

    stubs = _active_stubs()
    if stubs:
        st.info(
            "Chế độ khung tích hợp song song — các module đang dùng hàm giả (stub): "
            + ", ".join(stubs)
            + ". Khi các thành viên merge module thật, chạy lại `python -m src.build_index` để cập nhật chỉ mục."
        )

    if not DEFAULT_INDEX_PATH.is_file():
        st.warning(
            f"Chưa tìm thấy file chỉ mục `{DEFAULT_INDEX_PATH.relative_to(PROJECT_ROOT)}`. "
            "Vui lòng chạy `python -m src.build_index` hoặc bấm nút bên dưới để trích xuất đặc trưng."
        )
        if st.button("Khởi tạo chỉ mục Corel-1K ngay", type="primary"):
            with st.spinner("Đang tiền xử lý và trích xuất đặc trưng cho 1.000 ảnh..."):
                summary = build_feature_index()
            st.success(
                f"Đã lập chỉ mục {summary['num_images']} ảnh trong {summary['indexing_time_sec']:.2f}s."
            )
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
            st.info(f"Chuẩn hóa: α={alpha:.2f}, β={beta:.2f}, γ={gamma:.2f}")

        top_k = st.select_slider("Số lượng kết quả (Top-K)", options=[5, 10, 20], value=10)
        show_gabor = mode == "gabor" and st.checkbox("Hiển thị đường đặc trưng Gabor")
        if show_gabor:
            st.caption("Xanh ngọc · dọc　🟡 Chéo　🩷 Ngang")
            st.caption("Tối đa 64 nét trên vùng ảnh vuông dùng để tìm kiếm.")
        show_vis = st.checkbox("Hiển thị ảnh tiền xử lý (128×128)", value=True)

        st.divider()
        st.markdown(
            f"**Chỉ mục hiện tại:** {len(index)} ảnh\n\n"
            f"**Kích thước vector:** Edge `{index.edge_features.shape[1]}` · "
            f"LBP `{index.lbp_features.shape[1]}` · Gabor `{index.gabor_features.shape[1]}`"
        )

    tab_query, tab_eval = st.tabs(["🔎 Tìm kiếm ảnh", "📊 Kết quả đánh giá định lượng"])

    with tab_query:
        input_col, preview_col = st.columns([1.2, 1.8], gap="large")

        query_source = None
        query_display_img = None
        exclude_id: str | None = None
        query_caption = ""

        with input_col:
            source_choice = st.radio(
                "Nguồn ảnh truy vấn",
                ["Chọn từ ảnh mẫu (sample_images)", "Tải ảnh từ máy tính"],
                horizontal=True,
            )

            if source_choice == "Chọn từ ảnh mẫu (sample_images)":
                samples = list_sample_images(DEFAULT_SAMPLE_DIR)
                if not samples:
                    st.error("Thư mục `dataset/sample_images/` đang trống.")
                else:
                    categories = sorted({s["category"] for s in samples})
                    sel_cat = st.selectbox("Danh mục mẫu", categories)
                    cat_samples = [s for s in samples if s["category"] == sel_cat]
                    sel_item = st.selectbox(
                        "Chọn ảnh mẫu",
                        cat_samples,
                        format_func=lambda item: f"{item['image_id']} ({Path(item['filepath']).name})",
                    )
                    img_path = resolve_image_path(sel_item["filepath"])
                    query_source = img_path
                    exclude_id = sel_item["image_id"]
                    query_display_img = Image.open(img_path).convert("RGB")
                    query_caption = f"Mẫu: {sel_item['image_id']} | Lớp: {sel_item['category']}"
            else:
                uploaded = st.file_uploader(
                    "Tải lên ảnh truy vấn",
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
            if query_display_img is not None:
                st.subheader("Ảnh truy vấn")
                query_preview = st.empty()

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

            preview = gabor_mod.visualize_gabor(search_out["preprocessed_image"]) if show_gabor else query_display_img
            query_preview.image(preview, caption=query_caption, width=280)

            if show_vis:
                st.subheader("Ảnh sau tiền xử lý chuẩn (128×128 Grayscale)")
                gray_128 = search_out["preprocessed_image"]
                vis_cols = st.columns(3)
                vis_cols[0].image(gray_128, caption="Tiền xử lý 128×128 (Grayscale)", width=180)
                if hasattr(edge_mod, "visualize_edges"):
                    vis_cols[1].image(edge_mod.visualize_edges(gray_128), caption="Bản đồ biên (Edge)", width=180)
                if hasattr(lbp_mod, "visualize_lbp"):
                    vis_cols[2].image(lbp_mod.visualize_lbp(gray_128), caption="Bản đồ kết cấu (LBP)", width=180)

            st.subheader(
                f"Top-{search_out['top_k']} ảnh tương tự nhất "
                f"({search_out['query_time_ms']:.2f} ms)"
            )

            results = search_out["results"]
            if mode == "gabor":
                query_vec = gabor_mod.extract_features(search_out["preprocessed_image"])
                gabor_rows = dict(zip(index.image_ids, index.gabor_features))
                st.caption(
                    "Tương đồng Gabor so với ảnh truy vấn = (1 − khoảng cách Euclidean / √2) × 100%. "
                    "Điểm đo độ gần của kết cấu, không phải xác suất cùng loại đối tượng."
                )
            cols_per_row = 5
            for start_idx in range(0, len(results), cols_per_row):
                cols = st.columns(cols_per_row)
                for col, item in zip(cols, results[start_idx : start_idx + cols_per_row]):
                    with col:
                        distance = item["distance"]
                        similarity_text = f"{item['similarity'] * 100:.1f}%"
                        if mode == "gabor":
                            candidate = gabor_rows[item["image_id"]]
                            distance = float(np.linalg.norm(query_vec - candidate))
                            # Vector Gabor không âm, chuẩn L2 bằng 1 nên khoảng cách tối đa là √2.
                            if not query_vec.any() or not candidate.any():
                                similarity_text = "Không đủ kết cấu"
                            else:
                                percent = 100 * max(0.0, 1 - distance / np.sqrt(2))
                                similarity_text = f"{percent:.2f}%" if percent < 99.995 or distance == 0 else "&gt;99.99%"
                        res_path = resolve_image_path(item["filepath"])
                        if res_path.is_file():
                            result_img = gabor_mod.visualize_gabor(preprocess_image(res_path)) if show_gabor else str(res_path)
                            st.image(result_img, width="stretch")
                        st.markdown(
                            f"<div class='cbir-card'>"
                            f"<strong>#{item['rank']}</strong> "
                            f"<span class='cbir-badge'>{item['category']}</span>"
                            f"<div class='cbir-meta'>ID: <code>{item['image_id']}</code><br>"
                            f"Khoảng cách: <b>{distance:.4f}</b><br>"
                            f"Tương đồng: <b>{similarity_text}</b></div>"
                            f"</div>",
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

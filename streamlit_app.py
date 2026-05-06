from __future__ import annotations

import json
import tempfile
import os
from pathlib import Path

import streamlit as st
from PIL import Image

try:
    import fitz
except ImportError:
    fitz = None

from section1.ocr_pipeline import extract_text_and_sentences
from section2.classifier import SentenceClassificationPipeline
from section4.source_fidelity import sfs


def _save_bytes_to_temp(data: bytes, suffix: str) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        handle.write(data)
        return handle.name


def _run_ocr_on_image(image: Image.Image, engine: str) -> dict:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as handle:
        temp_path = Path(handle.name)
        image.save(temp_path)
    try:
        return extract_text_and_sentences(str(temp_path), force_engine=engine)
    finally:
        temp_path.unlink(missing_ok=True)


def _render_results(result: dict, label: str) -> None:
    st.subheader(label)
    st.caption(
        f"Engine requested: {result.get('engine_requested', 'auto')} | "
        f"Engine used: {result.get('engine', 'unknown')}"
    )
    st.text_area("Raw text", result.get("raw_text", ""), height=200)
    st.write("Sentences")
    st.write(result.get("sentences", []))
    low_conf = result.get("low_confidence_regions", [])
    st.write(f"Low-confidence regions: {len(low_conf)}")
    with st.expander("Low-confidence regions", expanded=False):
        st.json(low_conf)
    with st.expander("All OCR regions", expanded=False):
        st.json(result.get("ocr_regions", []))
    st.download_button(
        "Download JSON",
        data=json.dumps(result, ensure_ascii=False, indent=2),
        file_name="ocr_result.json",
        mime="application/json",
    )


def _render_section2_results(sentences: list[str]) -> None:
    st.subheader("Section 2 Classification")
    if not sentences:
        st.info("No sentences available for classification.")
        return
    if not os.getenv("OPENAI_API_KEY"):
        st.warning("OPENAI_API_KEY is not set. Classification requires an API key.")
        return
    pipeline = SentenceClassificationPipeline()
    results = pipeline.classify_sentences(sentences)
    st.table(
        [
            {
                "sentence": item.sentence,
                "label": item.label,
                "agent_path": " -> ".join(item.agent_path),
                "embedded_sentence": item.embedded_sentence or "",
                "original_flag": item.original_flag or "",
            }
            for item in results
        ]
    )


def _render_section4_metrics(default_predicted: str, page_label: str) -> None:
    st.subheader("Section 4 Source Fidelity Score")
    gt_key = f"ground_truth_{page_label}"
    pred_key = f"predicted_{page_label}"
    ground_truth = st.text_area("Ground truth", key=gt_key, height=120)
    predicted = st.text_area("Predicted", value=default_predicted, key=pred_key, height=120)
    if st.button("Compute SFS", key=f"sfs_{page_label}"):
        score = sfs(ground_truth, predicted)
        st.write({"sfs": score})


st.set_page_config(page_title="Handwriting OCR Demo", layout="wide")

st.title("Handwriting OCR Demo")
st.caption("Traditional OCR only. No LLMs used for extraction.")

with st.sidebar:
    st.header("Options")
    run_section2 = st.checkbox("Run Section 2 classification", value=False)
    run_section4 = st.checkbox("Compute Section 4 SFS", value=False)

engine_choice = st.selectbox(
    "OCR engine",
    options=[
        "auto",
        "easyocr_line",
        "paddleocr",
        "easyocr_binary",
        "easyocr_line_removed",
        "easyocr_grayscale",
        "tesseract",
    ],
    index=0,
)

uploaded = st.file_uploader("Upload an image or PDF", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp", "pdf"])

if uploaded is None:
    st.info("Upload a file to begin.")
    st.stop()

file_name = uploaded.name.lower()

if file_name.endswith(".pdf"):
    if fitz is None:
        st.error("PDF support requires PyMuPDF. Install it with: pip install PyMuPDF")
        st.stop()

    pdf_bytes = uploaded.getvalue()
    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    page_count = document.page_count
    st.write(f"PDF pages: {page_count}")

    process_all = st.checkbox("Process all pages", value=False)
    page_index = 0
    if not process_all:
        page_index = st.slider("Select a page", 1, page_count, 1) - 1

    if st.button("Run OCR"):
        page_indices = range(page_count) if process_all else [page_index]
        for idx in page_indices:
            page = document.load_page(idx)
            pix = page.get_pixmap(dpi=200, alpha=False)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            st.image(image, caption=f"Page {idx + 1}")
            result = _run_ocr_on_image(image, engine_choice)
            _render_results(result, f"Results - Page {idx + 1}")
            if run_section2:
                _render_section2_results(result.get("sentences", []))
            if run_section4:
                _render_section4_metrics(result.get("raw_text", ""), f"page_{idx + 1}")
else:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption=uploaded.name)

    if st.button("Run OCR"):
        result = _run_ocr_on_image(image, engine_choice)
        _render_results(result, "Results")
        if run_section2:
            _render_section2_results(result.get("sentences", []))
        if run_section4:
            _render_section4_metrics(result.get("raw_text", ""), "single")

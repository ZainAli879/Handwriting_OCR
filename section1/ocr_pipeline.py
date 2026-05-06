from __future__ import annotations

import re
from typing import Any

import cv2
import easyocr
import numpy as np

try:
    from paddleocr import PaddleOCR
except ImportError:
    PaddleOCR = None

try:
    import pytesseract
except ImportError:
    pytesseract = None

from section1.preprocessing import (
    apply_gamma_correction,
    apply_unsharp_mask,
    binarise_image,
    create_ocr_variants,
    crop_page_content,
    deskew_image,
    enhance_contrast,
    estimate_skew_angle,
    load_image,
    normalize_background,
    normalize_illumination,
    preprocess_image,
    remove_colored_ruled_lines,
    remove_noise,
    remove_ruled_lines,
)

LOW_CONFIDENCE_THRESHOLD = 0.50
USABLE_CONFIDENCE_THRESHOLD = 0.35
MIN_REGION_CONFIDENCE = 0.08
_EASYOCR_READER: easyocr.Reader | None = None
_PADDLEOCR_READER = None
_PADDLEOCR_RELAXED_READER = None
_EASYOCR_PARAMS = {
    "detail": 1,
    "paragraph": False,
    "text_threshold": 0.3,
    "low_text": 0.2,
    "link_threshold": 0.3,
    "contrast_ths": 0.1,
    "adjust_contrast": 0.7,
    "mag_ratio": 2.0,
}

# Tesseract page segmentation modes optimized for handwritten text
_TESSERACT_PSM_MODES = [
    {"psm": 6, "oem": 1},  # Single uniform block of text (best for paragraphs)
    {"psm": 4, "oem": 1},  # Single column of variable text
    {"psm": 11, "oem": 1}, # Sparse text - find as much text as possible
    {"psm": 3, "oem": 1},  # Fully automatic page segmentation
]


def _get_easyocr_reader() -> easyocr.Reader:
    global _EASYOCR_READER
    if _EASYOCR_READER is None:
        _EASYOCR_READER = easyocr.Reader(["en"], gpu=False)
    return _EASYOCR_READER


def _get_paddleocr_reader():
    global _PADDLEOCR_READER
    if PaddleOCR is None:
        return None
    if _PADDLEOCR_READER is None:
        constructors = (
            {"use_textline_orientation": True, "lang": "en"},
            {"use_angle_cls": True, "lang": "en"},
            {"lang": "en"},
        )
        last_error = None
        for kwargs in constructors:
            try:
                _PADDLEOCR_READER = PaddleOCR(**kwargs)
                break
            except (TypeError, ValueError) as exc:
                last_error = exc
        if _PADDLEOCR_READER is None and last_error is not None:
            raise last_error
    return _PADDLEOCR_READER


def _get_paddleocr_relaxed_reader():
    global _PADDLEOCR_RELAXED_READER
    if PaddleOCR is None:
        return None
    if _PADDLEOCR_RELAXED_READER is None:
        constructors = (
            {
                "use_textline_orientation": True,
                "lang": "en",
                "det_db_thresh": 0.2,
                "det_db_box_thresh": 0.3,
                "det_db_unclip_ratio": 2.2,
            },
            {
                "use_angle_cls": True,
                "lang": "en",
                "det_db_thresh": 0.2,
                "det_db_box_thresh": 0.3,
                "det_db_unclip_ratio": 2.2,
            },
            {
                "lang": "en",
                "det_db_thresh": 0.2,
                "det_db_box_thresh": 0.3,
                "det_db_unclip_ratio": 2.2,
            },
        )
        last_error = None
        for kwargs in constructors:
            try:
                _PADDLEOCR_RELAXED_READER = PaddleOCR(**kwargs)
                break
            except (TypeError, ValueError) as exc:
                last_error = exc
        if _PADDLEOCR_RELAXED_READER is None and last_error is not None:
            raise last_error
    return _PADDLEOCR_RELAXED_READER


def run_easyocr(image: np.ndarray) -> list[dict]:
    reader = _get_easyocr_reader()
    results = reader.readtext(image, **_EASYOCR_PARAMS)
    regions: list[dict] = []
    for bbox, text, confidence in results:
        normalized_bbox = [
            [int(point[0]), int(point[1])] for point in bbox
        ]
        regions.append(
            {
                "text": str(text),
                "confidence": float(confidence),
                "bbox": normalized_bbox,
            }
        )
    return regions


def run_easyocr_multiscale(image: np.ndarray) -> list[dict]:
    """
    Run EasyOCR at multiple image scales and merge results.

    Handwritten text varies greatly in size. Running OCR at multiple
    scales (0.8x, 1.0x, 1.5x) catches both large and small characters
    that might be missed at a single scale. Results are deduplicated
    by bounding box overlap.
    """
    scales = [0.8, 1.0, 1.5]
    all_regions: list[dict] = []

    for scale in scales:
        if scale != 1.0:
            scaled = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        else:
            scaled = image
        regions = run_easyocr(scaled)
        # Scale bounding boxes back to original coordinates
        for region in regions:
            bbox = region.get("bbox", [])
            if bbox:
                region["bbox"] = [[int(p[0] / scale), int(p[1] / scale)] for p in bbox]
        all_regions.extend(regions)

    # Deduplicate overlapping regions, keeping higher confidence
    return _deduplicate_regions(all_regions, iou_threshold=0.5)


def run_paddleocr(image: np.ndarray) -> list[dict]:
    reader = _get_paddleocr_reader()
    if reader is None:
        return []

    def _run_reader(active_reader) -> list[dict]:
        if active_reader is None:
            return []
        if hasattr(active_reader, "ocr"):
            results = active_reader.ocr(image, cls=True)
            return _parse_paddle_ocr_results(results)
        results = active_reader.predict(image)
        return _parse_paddle_predict_results(results)

    try:
        regions = _run_reader(reader)
        if regions:
            return regions
        # Retry with more permissive detector settings for faint handwriting.
        relaxed_reader = _get_paddleocr_relaxed_reader()
        return _run_reader(relaxed_reader)
    except Exception:
        return []


def _parse_paddle_ocr_results(results) -> list[dict]:
    regions: list[dict] = []
    if not results:
        return regions

    pages = results if _looks_like_page_result(results) else [results]
    for page in pages:
        if not page:
            continue
        for item in page:
            if not item or len(item) < 2:
                continue
            bbox, text_info = item[0], item[1]
            if not isinstance(text_info, (list, tuple)) or len(text_info) < 2:
                continue
            text, confidence = text_info[0], text_info[1]
            regions.append(
                {
                    "text": str(text),
                    "confidence": float(confidence),
                    "bbox": _normalize_bbox(bbox),
                }
            )
    return regions


def _parse_paddle_predict_results(results) -> list[dict]:
    regions: list[dict] = []
    if not results:
        return regions

    for result in results:
        data = result if isinstance(result, dict) else getattr(result, "res", {})
        texts = data.get("rec_texts") or data.get("texts") or []
        scores = data.get("rec_scores") or data.get("scores") or []
        boxes = data.get("rec_boxes") or data.get("dt_polys") or data.get("boxes") or []
        for index, text in enumerate(texts):
            confidence = float(scores[index]) if index < len(scores) else 0.0
            bbox = boxes[index] if index < len(boxes) else []
            regions.append(
                {
                    "text": str(text),
                    "confidence": confidence,
                    "bbox": _normalize_bbox(bbox),
                }
            )
    return regions


def _looks_like_page_result(results) -> bool:
    return (
        isinstance(results, list)
        and bool(results)
        and isinstance(results[0], list)
        and (not results[0] or isinstance(results[0][0], (list, tuple)))
    )


def _normalize_bbox(bbox) -> list[list[int]]:
    array = np.asarray(bbox).reshape(-1, 2) if len(bbox) else np.empty((0, 2))
    return [[int(point[0]), int(point[1])] for point in array]


def _load_clean_page(image_path: str) -> np.ndarray:
    image = remove_colored_ruled_lines(crop_page_content(load_image(image_path)))
    return cv2.resize(image, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)


def _prepare_grayscale_variant(image_path: str) -> np.ndarray:
    image = _load_clean_page(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    normalized = normalize_background(gray)
    enhanced = enhance_contrast(normalized)
    denoised = remove_noise(enhanced)
    deskewed = deskew_image(denoised)
    return deskewed


def _prepare_line_inputs(image_path: str) -> tuple[np.ndarray, np.ndarray]:
    image = _load_clean_page(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    normalized = normalize_background(gray)
    enhanced = enhance_contrast(normalized)
    denoised = remove_noise(enhanced)
    angle = estimate_skew_angle(denoised)
    deskewed = deskew_image(denoised, angle)
    binary = binarise_image(deskewed)
    line_removed = remove_ruled_lines(binary)
    return deskewed, line_removed


def _detect_text_lines(binary: np.ndarray) -> list[tuple[int, int, int, int]]:
    if binary.ndim != 2:
        raise ValueError("Line detection expects a single-channel binary image")
    inverted = 255 - binary
    ink = cv2.morphologyEx(
        inverted,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
        iterations=1,
    )

    row_counts = np.count_nonzero(ink > 0, axis=1)
    nonzero_counts = row_counts[row_counts > 0]
    percentile_floor = int(np.percentile(nonzero_counts, 45)) if nonzero_counts.size else 0
    min_ink_per_row = max(8, binary.shape[1] // 14, percentile_floor)
    active_rows = np.where(row_counts >= min_ink_per_row)[0]
    if active_rows.size == 0:
        return []

    segments: list[tuple[int, int]] = []
    start = int(active_rows[0])
    previous = int(active_rows[0])
    max_gap = max(4, binary.shape[0] // 180)
    for row in active_rows[1:]:
        row = int(row)
        if row - previous <= max_gap:
            previous = row
            continue
        segments.append((start, previous))
        start = row
        previous = row
    segments.append((start, previous))

    boxes: list[tuple[int, int, int, int]] = []
    min_height = max(10, binary.shape[0] // 120)
    min_width = max(35, binary.shape[1] // 12)
    for y1, y2 in segments:
        if y2 - y1 + 1 < min_height:
            continue
        band = ink[y1 : y2 + 1, :]
        col_counts = np.count_nonzero(band > 0, axis=0)
        active_cols = np.where(col_counts > 0)[0]
        if active_cols.size == 0:
            continue
        x1 = int(active_cols[0])
        x2 = int(active_cols[-1])
        width = x2 - x1 + 1
        height = y2 - y1 + 1
        if width < min_width:
            continue
        boxes.append((x1, y1, width, height))

    boxes.sort(key=lambda item: item[1])
    merged: list[tuple[int, int, int, int]] = []
    for x, y, width, height in boxes:
        if not merged:
            merged.append((x, y, width, height))
            continue
        last_x, last_y, last_w, last_h = merged[-1]
        last_bottom = last_y + last_h
        if y <= last_bottom + max_gap:
            new_x = min(last_x, x)
            new_y = min(last_y, y)
            new_right = max(last_x + last_w, x + width)
            new_bottom = max(last_bottom, y + height)
            merged[-1] = (new_x, new_y, new_right - new_x, new_bottom - new_y)
        else:
            merged.append((x, y, width, height))

    return merged


def _offset_bbox(bbox: list[list[int]], offset_x: int, offset_y: int) -> list[list[int]]:
    return [[point[0] + offset_x, point[1] + offset_y] for point in bbox]


def _run_easyocr_on_lines(grayscale: np.ndarray, binary: np.ndarray) -> list[dict]:
    line_boxes = _detect_text_lines(binary)
    if not line_boxes:
        return []

    regions: list[dict] = []
    padding = 6
    height, width = grayscale.shape[:2]
    for x, y, w, h in line_boxes:
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(width, x + w + padding)
        y2 = min(height, y + h + padding)
        crop = grayscale[y1:y2, x1:x2]
        line_regions = run_easyocr(crop)
        line_regions = _filter_artifact_regions(line_regions, crop.shape[:2])
        if not line_regions:
            continue

        line_regions.sort(key=lambda region: _bbox_left(region.get("bbox") or []))
        text = " ".join(region["text"].strip() for region in line_regions if region["text"].strip())
        if not text:
            continue
        confidence = _average_confidence(line_regions)
        regions.append(
            {
                "text": text,
                "confidence": confidence,
                "bbox": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
            }
        )
    return regions


def _average_confidence(regions: list[dict]) -> float:
    if not regions:
        return 0.0
    total = sum(region.get("confidence", 0.0) for region in regions)
    return float(total) / len(regions)


def _alpha_ratio(regions: list[dict]) -> float:
    text = "".join(region.get("text", "") for region in regions)
    total = sum(1 for ch in text if not ch.isspace())
    if total == 0:
        return 0.0
    alpha = sum(1 for ch in text if ch.isalpha())
    return alpha / total


def _low_confidence_ratio(regions: list[dict]) -> float:
    if not regions:
        return 1.0
    low_count = sum(
        1 for region in regions if region.get("confidence", 0.0) < LOW_CONFIDENCE_THRESHOLD
    )
    return low_count / len(regions)


def _confidence_summary(regions: list[dict]) -> dict:
    return {
        "average_confidence": _average_confidence(regions),
        "low_confidence_ratio": _low_confidence_ratio(regions),
        "region_count": len(regions),
        "needs_human_review": _low_confidence_ratio(regions) > 0.35,
    }


def _usable_regions(regions: list[dict]) -> list[dict]:
    usable = [
        region for region in regions
        if region.get("confidence", 0.0) >= USABLE_CONFIDENCE_THRESHOLD
    ]
    return usable if usable else regions


def _review_text(regions: list[dict]) -> str:
    lines: list[str] = []
    for region in regions:
        text = str(region.get("text", "")).strip()
        if not text:
            continue
        confidence = float(region.get("confidence", 0.0))
        if confidence < LOW_CONFIDENCE_THRESHOLD:
            lines.append(f"[uncertain {confidence:.2f}] {text}")
        else:
            lines.append(text)
    return "\n".join(lines)


def _score_regions(regions: list[dict]) -> float:
    """
    Score OCR output quality using a weighted combination of metrics.

    The scoring function evaluates:
    - Average confidence (primary signal of OCR certainty)
    - Alphabetic ratio (penalizes garbage/symbol-heavy output)
    - Low-confidence ratio (penalizes uncertain reads)
    - Region count (favors complete extractions up to a point)
    """
    if not regions:
        return 0.0
    avg_conf = _average_confidence(regions)
    alpha = _alpha_ratio(regions)
    low_conf_ratio = _low_confidence_ratio(regions)
    region_count_bonus = 0.05 * min(len(regions), 12) / 12

    # Penalize outputs with very few regions (likely incomplete)
    completeness_penalty = 0.0
    if len(regions) < 2:
        completeness_penalty = 0.15

    return (
        avg_conf
        + 0.15 * alpha
        - 0.10 * low_conf_ratio
        + region_count_bonus
        - completeness_penalty
    )


def _select_best_regions(*candidates: list[dict]) -> list[dict]:
    if not candidates:
        return []
    best = candidates[0]
    best_score = _score_regions(best)
    for candidate in candidates[1:]:
        score = _score_regions(candidate)
        if score > best_score + 0.01:
            best = candidate
            best_score = score
        elif score == best_score and len(candidate) > len(best):
            best = candidate
    return best


def _select_best_candidate(candidates: list[tuple[str, list[dict]]]) -> tuple[str, list[dict]]:
    non_empty = [(engine, regions) for engine, regions in candidates if regions]
    if not non_empty:
        return "none", []

    best_engine, best_regions = non_empty[0]
    best_score = _score_regions(best_regions)
    for engine, regions in non_empty[1:]:
        score = _score_regions(regions)
        if score > best_score + 0.01:
            best_engine = engine
            best_regions = regions
            best_score = score
        elif score == best_score and len(regions) > len(best_regions):
            best_engine = engine
            best_regions = regions
    return best_engine, best_regions


def _normalize_engine_name(value: str) -> str:
    return value.strip().lower().replace(" ", "_")


def _bbox_top(bbox: list) -> float:
    ys = [point[1] for point in bbox] if bbox else []
    return float(min(ys)) if ys else 0.0


def _bbox_left(bbox: list) -> float:
    xs = [point[0] for point in bbox] if bbox else []
    return float(min(xs)) if xs else 0.0


def _bbox_size(bbox: list) -> tuple[float, float]:
    if not bbox:
        return 0.0, 0.0
    xs = [point[0] for point in bbox]
    ys = [point[1] for point in bbox]
    return float(max(xs) - min(xs)), float(max(ys) - min(ys))


def _filter_artifact_regions(regions: list[dict], image_shape: tuple[int, int]) -> list[dict]:
    height, width = image_shape[:2]
    filtered: list[dict] = []
    for region in regions:
        text = str(region.get("text", "")).strip()
        if not text:
            continue
        confidence = float(region.get("confidence", 0.0))
        bbox_width, bbox_height = _bbox_size(region.get("bbox") or [])
        alpha_numeric_count = sum(ch.isalnum() for ch in text)
        if confidence < MIN_REGION_CONFIDENCE:
            continue
        if alpha_numeric_count == 0:
            continue
        if bbox_width < max(8, width * 0.015) or bbox_height < max(5, height * 0.006):
            continue
        if len(text) == 1 and confidence < LOW_CONFIDENCE_THRESHOLD:
            continue
        filtered.append(region)
    return filtered


def _deduplicate_regions(regions: list[dict], iou_threshold: float = 0.5) -> list[dict]:
    """
    Remove duplicate OCR regions based on bounding box IoU overlap.

    When running multi-scale OCR or multiple engines, the same text
    region may be detected multiple times. This function keeps the
    highest-confidence detection when bounding boxes overlap significantly.
    """
    if not regions:
        return []

    # Sort by confidence descending
    sorted_regions = sorted(regions, key=lambda r: r.get("confidence", 0.0), reverse=True)
    kept: list[dict] = []

    for region in sorted_regions:
        bbox = region.get("bbox", [])
        if not bbox:
            continue
        # Check IoU against all kept regions
        is_duplicate = False
        for kept_region in kept:
            kept_bbox = kept_region.get("bbox", [])
            if not kept_bbox:
                continue
            iou = _compute_iou(bbox, kept_bbox)
            if iou > iou_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            kept.append(region)

    # Restore original reading order (top-to-bottom, left-to-right)
    kept.sort(key=lambda r: (_bbox_top(r.get("bbox", [])), _bbox_left(r.get("bbox", []))))
    return kept


def _compute_iou(bbox_a: list[list[int]], bbox_b: list[list[int]]) -> float:
    """Compute Intersection over Union for two bounding boxes."""
    def _bbox_to_rect(bbox):
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        return min(xs), min(ys), max(xs), max(ys)

    ax1, ay1, ax2, ay2 = _bbox_to_rect(bbox_a)
    bx1, by1, bx2, by2 = _bbox_to_rect(bbox_b)

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union_area = area_a + area_b - inter_area

    return inter_area / union_area if union_area > 0 else 0.0


def _infer_image_height(ocr_regions: list[dict]) -> int | None:
    max_y = 0.0
    for region in ocr_regions:
        bbox = region.get("bbox") or []
        ys = [point[1] for point in bbox] if bbox else []
        if ys:
            max_y = max(max_y, max(ys))
    return int(max_y) if max_y > 0 else None


def is_probable_metadata(region: dict, image_height: int | None = None) -> bool:
    text = str(region.get("text", "")).strip()
    if not text:
        return False

    bbox = region.get("bbox") or []
    top_y = _bbox_top(bbox)
    if image_height is not None and image_height > 0:
        if top_y > 0.18 * image_height:
            return False

    lower = text.lower()
    date_pattern = (
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"
        r"|\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b"
    )
    if re.search(date_pattern, lower):
        return True
    if re.search(r"\b(name|student|author)\b", lower):
        return True
    if re.search(r"\b(class|grade|period|teacher|room|section)\b", lower):
        return True
    if re.search(r"\b(page|pg)\b", lower) or re.search(r"\b[a-z]{2,4}\d{2,4}\b", lower):
        return True

    words = text.split()
    if len(text) <= 20 and len(words) <= 4:
        return True
    if len(text) <= 30 and text.isupper():
        return True

    return False


def remove_page_metadata(ocr_regions: list[dict]) -> list[dict]:
    image_height = _infer_image_height(ocr_regions)
    return [
        region for region in ocr_regions if not is_probable_metadata(region, image_height)
    ]


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def segment_sentences(text: str) -> list[str]:
    if not text:
        return []
    parts = re.split(_SENTENCE_SPLIT_RE, text.strip())
    return [part.strip() for part in parts if part.strip()]


def _run_tesseract_single(image: np.ndarray, psm: int = 6, oem: int = 1) -> list[dict]:
    """
    Run Tesseract with specific PSM and OEM configuration.

    Parameters:
        psm: Page segmentation mode
            3 = Fully automatic page segmentation
            4 = Single column of variable text
            6 = Single uniform block of text (best for handwritten paragraphs)
            11 = Sparse text - find as much text as possible
        oem: OCR engine mode
            1 = LSTM neural network only (best for handwriting)
    """
    if pytesseract is None:
        return []

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    try:
        data = pytesseract.image_to_data(
            gray,
            output_type=pytesseract.Output.DICT,
            config=f"--psm {psm} --oem {oem} -l eng"
        )
    except Exception:
        return []

    regions: list[dict] = []
    for i in range(len(data["text"])):
        text = data["text"][i].strip()
        conf = data["conf"][i]
        if not text or conf == "-1":
            continue
        try:
            confidence = float(conf) / 100.0
        except ValueError:
            confidence = 0.0

        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        bbox = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
        regions.append({
            "text": text,
            "confidence": confidence,
            "bbox": bbox
        })
    return regions


def _run_tesseract(image: np.ndarray) -> list[dict]:
    """
    Run Tesseract across multiple PSM modes and return the best result.

    Different page segmentation modes produce very different results on
    handwritten text. PSM 6 works best for paragraph-style handwriting,
    PSM 11 for scattered/sparse text, and PSM 4 for single-column text.
    We run all modes and select the best-scoring output.
    """
    all_results: list[list[dict]] = []

    for config in _TESSERACT_PSM_MODES:
        regions = _run_tesseract_single(image, psm=config["psm"], oem=config["oem"])
        if regions:
            all_results.append(regions)

    if not all_results:
        return []

    # Select the best result by scoring
    best = all_results[0]
    best_score = _score_regions(best)
    for result in all_results[1:]:
        score = _score_regions(result)
        if score > best_score:
            best = result
            best_score = score

    return best


def _run_ensemble_on_variants(image_path: str) -> list[tuple[str, list[dict]]]:
    """
    Generate multiple preprocessing variants and run appropriate OCR engines on each.

    Returns a list of (engine_name, regions) tuples for ensemble selection.
    """
    candidates: list[tuple[str, list[dict]]] = []

    try:
        variants = create_ocr_variants(image_path)
    except Exception:
        # Fallback to single standard preprocessing
        variants = {"standard": preprocess_image(image_path)}

    # Map variants to engines based on their strengths
    variant_engine_map = {
        # EasyOCR performs best on grayscale/contrast-enhanced images
        "grayscale_sharp": "easyocr_grayscale",
        "high_contrast": "easyocr_high_contrast",
        "grayscale_thick": "easyocr_thick",
        # Tesseract prefers binary images with its LSTM engine
        "standard": "tesseract_binary",
        "binary_clean": "tesseract_clean",
        # PaddleOCR benefits from both color and grayscale
        "slurred": "paddleocr_slurred",
        "upscaled_2x": "easyocr_upscaled",
    }

    for variant_name, image in variants.items():
        engine_label = variant_engine_map.get(variant_name, variant_name)

        # Run EasyOCR on grayscale variants
        if "easyocr" in engine_label:
            try:
                if variant_name == "upscaled_2x":
                    regions = run_easyocr_multiscale(image)
                else:
                    regions = run_easyocr(image)
                regions = _filter_artifact_regions(regions, image.shape[:2])
                if regions:
                    candidates.append((engine_label, regions))

                # Also try line-level OCR on grayscale variants
                if variant_name in ("grayscale_sharp", "grayscale_thick"):
                    try:
                        _, binary = _prepare_line_inputs(image_path)
                        line_regions = _run_easyocr_on_lines(image, binary)
                        if line_regions:
                            candidates.append((f"{engine_label}_line", line_regions))
                    except Exception:
                        pass
            except Exception:
                pass

        # Run Tesseract on binary variants
        elif "tesseract" in engine_label:
            try:
                regions = _run_tesseract(image)
                regions = _filter_artifact_regions(regions, image.shape[:2])
                if regions:
                    candidates.append((engine_label, regions))
            except Exception:
                pass

        # Run PaddleOCR on select variants
        elif "paddleocr" in engine_label:
            try:
                regions = run_paddleocr(image)
                regions = _filter_artifact_regions(regions, image.shape[:2])
                if regions:
                    candidates.append((engine_label, regions))
            except Exception:
                pass

    # Also run PaddleOCR on color images (its DB detector sometimes works better on color)
    try:
        clean_color = _load_clean_page(image_path)
        raw_color = load_image(image_path)

        paddle_color = run_paddleocr(clean_color)
        paddle_color = _filter_artifact_regions(paddle_color, clean_color.shape[:2])
        if paddle_color:
            candidates.append(("paddleocr_color", paddle_color))

        paddle_raw = run_paddleocr(raw_color)
        paddle_raw = _filter_artifact_regions(paddle_raw, raw_color.shape[:2])
        if paddle_raw:
            candidates.append(("paddleocr_raw", paddle_raw))
    except Exception:
        pass

    return candidates


def extract_text_and_sentences(image_path: str, force_engine: str | None = None) -> dict:
    """
    Runs preprocessing, multi-variant OCR extraction, metadata filtering,
    sentence segmentation, and confidence flagging.

    Uses a multi-engine ensemble approach: generates multiple preprocessing
    variants, runs appropriate OCR engines on each, and selects the best
    output using a composite scoring function.

    Returns a structured dictionary.
    """
    requested_engine = (
        _normalize_engine_name(force_engine)
        if force_engine and force_engine.strip()
        else "auto"
    )

    # Build the candidate list using ensemble approach
    if requested_engine == "auto":
        candidates = _run_ensemble_on_variants(image_path)

        # Add traditional single-pipeline variants as additional candidates
        preprocessed = preprocess_image(image_path)
        clean_color = _load_clean_page(image_path)
        raw_color = load_image(image_path)
        line_gray, line_binary = _prepare_line_inputs(image_path)
        line_regions = _run_easyocr_on_lines(line_gray, line_binary)

        ocr_regions = run_easyocr(preprocessed)
        ocr_regions = _filter_artifact_regions(ocr_regions, preprocessed.shape[:2])

        line_removed = remove_ruled_lines(preprocessed)
        line_removed_regions = run_easyocr(line_removed)
        line_removed_regions = _filter_artifact_regions(line_removed_regions, line_removed.shape[:2])

        grayscale_variant = _prepare_grayscale_variant(image_path)
        grayscale_regions = run_easyocr(grayscale_variant)
        grayscale_regions = _filter_artifact_regions(grayscale_regions, grayscale_variant.shape[:2])

        tesseract_regions = []
        try:
            tesseract_regions = _run_tesseract(grayscale_variant)
            tesseract_regions = _filter_artifact_regions(tesseract_regions, grayscale_variant.shape[:2])
        except Exception:
            pass

        paddle_regions_clean = run_paddleocr(clean_color)
        paddle_regions_raw = run_paddleocr(raw_color)
        paddle_regions = paddle_regions_clean or paddle_regions_raw
        paddle_regions_filtered = _filter_artifact_regions(
            paddle_regions,
            clean_color.shape[:2] if paddle_regions is paddle_regions_clean else raw_color.shape[:2],
        )

        legacy_candidates = [
            ("easyocr_line", line_regions),
            ("paddleocr", paddle_regions_filtered),
            ("easyocr_binary", ocr_regions),
            ("easyocr_line_removed", line_removed_regions),
            ("easyocr_grayscale", grayscale_regions),
            ("tesseract", tesseract_regions),
        ]

        # Merge ensemble and legacy candidates
        candidates.extend(legacy_candidates)

        # Select the best candidate
        selected_engine, ocr_regions = _select_best_candidate(candidates)

        # Prefer line-level EasyOCR if it scores well enough
        if (
            selected_engine != "paddleocr"
            and len(line_regions) >= 3
            and _score_regions(line_regions) >= 0.20
            and _score_regions(line_regions) >= _score_regions(ocr_regions) - 0.05
        ):
            selected_engine = "easyocr_line"
            ocr_regions = line_regions
    else:
        # Forced engine: use the traditional approach with requested engine
        preprocessed = preprocess_image(image_path)
        clean_color = _load_clean_page(image_path)
        raw_color = load_image(image_path)
        line_gray, line_binary = _prepare_line_inputs(image_path)
        line_regions = _run_easyocr_on_lines(line_gray, line_binary)

        ocr_regions = run_easyocr(preprocessed)
        ocr_regions = _filter_artifact_regions(ocr_regions, preprocessed.shape[:2])

        line_removed = remove_ruled_lines(preprocessed)
        line_removed_regions = run_easyocr(line_removed)
        line_removed_regions = _filter_artifact_regions(line_removed_regions, line_removed.shape[:2])

        grayscale_variant = _prepare_grayscale_variant(image_path)
        grayscale_regions = run_easyocr(grayscale_variant)
        grayscale_regions = _filter_artifact_regions(grayscale_regions, grayscale_variant.shape[:2])

        tesseract_regions = []
        try:
            tesseract_regions = _run_tesseract(grayscale_variant)
            tesseract_regions = _filter_artifact_regions(tesseract_regions, grayscale_variant.shape[:2])
        except Exception:
            pass

        paddle_regions_clean = run_paddleocr(clean_color)
        paddle_regions_raw = run_paddleocr(raw_color)
        paddle_regions = paddle_regions_clean or paddle_regions_raw
        paddle_regions_filtered = _filter_artifact_regions(
            paddle_regions,
            clean_color.shape[:2] if paddle_regions is paddle_regions_clean else raw_color.shape[:2],
        )

        all_candidates = [
            ("easyocr_line", line_regions),
            ("paddleocr", paddle_regions_filtered),
            ("easyocr_binary", ocr_regions),
            ("easyocr_line_removed", line_removed_regions),
            ("easyocr_grayscale", grayscale_regions),
            ("tesseract", tesseract_regions),
        ]

        candidate_map = {engine: regions for engine, regions in all_candidates}
        selected_engine = requested_engine
        ocr_regions = candidate_map.get(requested_engine, [])

    raw_text = "\n".join(region["text"] for region in ocr_regions)
    low_confidence_regions = [
        region for region in ocr_regions if region["confidence"] < LOW_CONFIDENCE_THRESHOLD
    ]

    filtered_regions = remove_page_metadata(ocr_regions)
    usable_regions = _usable_regions(filtered_regions)
    usable_text = " ".join(region["text"] for region in usable_regions)
    sentences = segment_sentences(usable_text)

    return {
        "image_path": image_path,
        "engine": selected_engine,
        "engine_requested": requested_engine,
        "raw_text": raw_text,
        "usable_text": usable_text,
        "review_text": _review_text(ocr_regions),
        "sentences": sentences,
        "confidence_summary": _confidence_summary(ocr_regions),
        "low_confidence_regions": low_confidence_regions,
        "ocr_regions": ocr_regions,
    }
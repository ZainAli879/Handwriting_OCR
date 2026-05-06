from __future__ import annotations

import os
from typing import Callable

import cv2
import numpy as np


def load_image(image_path: str) -> np.ndarray:
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image path does not exist: {image_path}")
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    return image


def crop_page_content(image: np.ndarray) -> np.ndarray:
    """
    Trim scanner/camera borders while preserving the handwritten page content.
    This mainly removes dark frame bars that OCR engines often read as glyphs.
    """
    if image.size == 0:
        return image

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    page_mask = gray > 25
    coords = cv2.findNonZero(page_mask.astype(np.uint8))
    if coords is None:
        return image

    x, y, width, height = cv2.boundingRect(coords)
    margin = 4
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(image.shape[1], x + width + margin)
    y2 = min(image.shape[0], y + height + margin)
    cropped = image[y1:y2, x1:x2]
    return cropped if cropped.size else image


def remove_colored_ruled_lines(image: np.ndarray) -> np.ndarray:
    """
    Remove colored notebook rules before grayscale conversion.
    Pencil/gray handwriting tends to have low saturation, while ruled page
    lines are usually blue, green, or red.
    """
    if image.ndim != 3:
        return image

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    colored_mask = ((saturation > 25) & (value > 80)).astype(np.uint8) * 255

    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(25, image.shape[1] // 12), 1),
    )
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, max(25, image.shape[0] // 8)),
    )
    horizontal_lines = cv2.morphologyEx(
        colored_mask,
        cv2.MORPH_OPEN,
        horizontal_kernel,
        iterations=1,
    )
    vertical_lines = cv2.morphologyEx(
        colored_mask,
        cv2.MORPH_OPEN,
        vertical_kernel,
        iterations=1,
    )
    line_mask = cv2.bitwise_or(horizontal_lines, vertical_lines)
    if float(np.mean(line_mask > 0)) < 0.001:
        return image

    line_mask = cv2.dilate(
        line_mask,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )
    return cv2.inpaint(image, line_mask, 3, cv2.INPAINT_TELEA)


def apply_gamma_correction(gray: np.ndarray, gamma: float = 1.5) -> np.ndarray:
    """
    Apply gamma correction to brighten faint handwriting strokes.

    Handwriting often uses light pencil strokes or faded ink that
    standard preprocessing may miss. Gamma correction < 1 brightens
    dark regions (faint strokes), while gamma > 1 darkens light regions.
    For handwritten text, gamma around 1.2-1.8 helps bring out faint strokes.
    """
    inv_gamma = 1.0 / gamma
    table = np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]
    ).astype(np.uint8)
    return cv2.LUT(gray, table)


def apply_unsharp_mask(
    gray: np.ndarray, blur_size: tuple[int, int] = (0, 0), sigma: float = 1.0, strength: float = 1.5
) -> np.ndarray:
    """
    Sharpen handwriting strokes using unsharp masking.

    Handwriting often has soft edges from pencil lead or pen bleeding.
    Unsharp mask creates a blurred copy, subtracts it from the original,
    and adds the difference back with amplification. This makes stroke
    edges crisper without adding noise.

    Parameters:
        blur_size: Gaussian blur kernel size. (0, 0) means auto-compute from sigma.
        sigma: Gaussian blur standard deviation.
        strength: Amplification factor for the sharpened detail.
    """
    blurred = cv2.GaussianBlur(gray, blur_size, sigmaX=sigma)
    sharpened = cv2.addWeighted(gray, 1.0 + strength, blurred, -strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def apply_bilateral_filter(gray: np.ndarray, d: int = 7, sigma_color: float = 75, sigma_space: float = 75) -> np.ndarray:
    """
    Apply edge-preserving bilateral filtering for noise reduction.

    Unlike Gaussian blur, bilateral filtering smooths homogeneous regions
    while preserving sharp edges - critical for maintaining the distinction
    between handwriting strokes and background. This is especially useful
    for scanned documents with paper texture noise.
    """
    return cv2.bilateralFilter(gray, d, sigma_color, sigma_space)


def normalize_illumination(gray: np.ndarray, blur_kernel: int = 51) -> np.ndarray:
    """
    Normalize uneven illumination using large-kernel Gaussian subtraction.

    Scanned or photographed handwritten pages often have lighting gradients
    from page curl, lamp position, or scanner bed unevenness. This function
    estimates the background illumination by heavy blurring and divides
    the original image by this estimate, producing a uniformly lit image.
    """
    if blur_kernel % 2 == 0:
        blur_kernel += 1
    blurred = cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)
    blurred = np.where(blurred == 0, 1, blurred)
    normalized = cv2.divide(gray, blurred, scale=255)
    return normalized


def remove_speckles(gray: np.ndarray, min_area: int = 10) -> np.ndarray:
    """
    Remove isolated salt-and-pepper speckle noise using connected component analysis.

    Small isolated dots from scan artifacts or JPEG compression can be
    misread as punctuation dots or diacritics by OCR. This function finds
    all connected components and removes those below a minimum area threshold.
    """
    binary = gray.copy()
    if binary.dtype != np.uint8:
        binary = binary.astype(np.uint8)
    _, binary = cv2.threshold(binary, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cleaned = np.zeros_like(gray)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == i] = gray[labels == i]
    return cleaned


def thicken_strokes(gray: np.ndarray, kernel_size: int = 2) -> np.ndarray:
    """
    Apply morphological closing to thicken thin handwriting strokes.

    Thin pencil strokes or light pen marks can be too faint for OCR
    engines to detect reliably. Morphological closing (dilation followed
    by erosion) thickens strokes while preserving their overall shape.
    This is particularly effective for cursive handwriting with thin connectors.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    binary = gray.copy()
    if binary.dtype != np.uint8:
        binary = binary.astype(np.uint8)
    _, binary = cv2.threshold(binary, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thickened = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    return thickened


def slur_strokes(gray: np.ndarray, kernel_size: int = 2) -> np.ndarray:
    """
    Dilate handwriting strokes to make them more OCR-detectable.

    For very thin or light handwriting, dilation expands stroke width
    making each character more recognizable by traditional OCR. The
    kernel size is small to avoid merging adjacent characters.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    binary = gray.copy()
    if binary.dtype != np.uint8:
        binary = binary.astype(np.uint8)
    _, binary = cv2.threshold(binary, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dilated = cv2.dilate(binary, kernel, iterations=1)
    return dilated


def enhance_contrast(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def normalize_background(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=25)
    normalized = cv2.divide(gray, blurred, scale=255)
    return normalized


def remove_noise(gray: np.ndarray) -> np.ndarray:
    denoised = cv2.medianBlur(gray, 3)
    denoised = cv2.bilateralFilter(denoised, 5, 50, 50)
    return denoised


def remove_ruled_lines(binary: np.ndarray) -> np.ndarray:
    if binary.ndim != 2:
        raise ValueError("Line removal expects a single-channel binary image")
    inverted = 255 - binary
    kernel_width = max(30, binary.shape[1] // 15)
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 1))
    line_mask = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, horizontal_kernel, iterations=1)
    line_ratio = float(np.mean(line_mask > 0))
    if line_ratio < 0.005:
        return binary
    cleaned = cv2.subtract(inverted, line_mask)
    return 255 - cleaned


def estimate_skew_angle(gray: np.ndarray) -> float:
    if gray.ndim != 2:
        raise ValueError("Skew estimation expects a single-channel image")
    if float(np.std(gray)) < 2.0:
        return 0.0
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=80,
        minLineLength=max(30, gray.shape[1] // 4),
        maxLineGap=20,
    )

    angles: list[float] = []
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if -30 <= angle <= 30:
                angles.append(angle)

    if angles:
        return float(np.median(angles))

    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    foreground_ratio = float(np.mean(bw > 0))
    if foreground_ratio < 0.001 or foreground_ratio > 0.95:
        return 0.0
    coords = np.column_stack(np.where(bw > 0))
    if coords.size == 0:
        return 0.0
    rect = cv2.minAreaRect(coords)
    angle = rect[-1]
    if angle > 45:
        angle = 90 - angle
    elif angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    return float(angle)


def deskew_image(gray: np.ndarray, angle: float | None = None) -> np.ndarray:
    if angle is None:
        angle = estimate_skew_angle(gray)
    if abs(angle) < 0.1:
        return gray
    height, width = gray.shape[:2]
    center = (width // 2, height // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        gray,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated


def binarise_image(gray: np.ndarray) -> np.ndarray:
    height, width = gray.shape[:2]
    block_size = max(31, (min(height, width) // 12) | 1)
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        12,
    )
    white_ratio = float(np.mean(binary == 255))
    if white_ratio < 0.2 or white_ratio > 0.98:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def create_ocr_variants(image_path: str) -> dict[str, np.ndarray]:
    """
    Generate multiple preprocessed image variants optimized for different OCR engines.

    Different OCR engines respond differently to preprocessing parameters.
    This function creates a diverse set of variants that trade off between
    stroke enhancement, noise reduction, and binarization thresholds.

    Variants produced:
        - standard: Default preprocessing pipeline (binary output)
        - grayscale_sharp: Deskewed grayscale with contrast enhancement and unsharp mask
        - grayscale_thick: Grayscale with stroke thickening for faint handwriting
        - binary_clean: Aggressively denoised binary for clean documents
        - high_contrast: CLAHE-enhanced with gamma correction for faded text
        - slurred: Stroke-dilated variant for very thin cursive
        - upscaled_2x: 2x upscaled grayscale (OCR often benefits from higher resolution)

    Returns:
        Dictionary mapping variant name to preprocessed image array.
    """
    image = remove_colored_ruled_lines(crop_page_content(load_image(image_path)))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    variants: dict[str, np.ndarray] = {}

    # Upscale early for better processing
    upscaled = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

    # 1. Standard pipeline (binary)
    normalized = normalize_background(upscaled)
    enhanced = enhance_contrast(normalized)
    denoised = remove_noise(enhanced)
    deskewed = deskew_image(denoised)
    variants["standard"] = binarise_image(deskewed)

    # 2. Grayscale sharp (good for EasyOCR which prefers grayscale)
    gamma_corrected = apply_gamma_correction(upscaled, gamma=1.4)
    illum_normalized = normalize_illumination(gamma_corrected)
    contrast_enhanced = enhance_contrast(illum_normalized)
    bilateral_denoised = apply_bilateral_filter(contrast_enhanced, d=9, sigma_color=75, sigma_space=75)
    sharpened = apply_unsharp_mask(bilateral_denoised, sigma=1.2, strength=1.8)
    variants["grayscale_sharp"] = deskew_image(sharpened)

    # 3. Grayscale thick (for faint/thin handwriting)
    gamma_bright = apply_gamma_correction(upscaled, gamma=1.6)
    norm_thick = normalize_illumination(gamma_bright)
    enh_thick = enhance_contrast(norm_thick)
    denoised_thick = cv2.medianBlur(enh_thick, 3)
    deskewed_thick = deskew_image(denoised_thick)
    variants["grayscale_thick"] = thicken_strokes(deskewed_thick, kernel_size=2)

    # 4. Binary clean (aggressive denoising for clean documents)
    bilat = apply_bilateral_filter(upscaled, d=11, sigma_color=100, sigma_space=100)
    norm_clean = normalize_background(bilat)
    enh_clean = enhance_contrast(norm_clean)
    speckle_removed = remove_speckles(enh_clean, min_area=15)
    deskewed_clean = deskew_image(speckle_removed)
    variants["binary_clean"] = binarise_image(deskewed_clean)

    # 5. High contrast (for faded/light pencil text)
    gamma_fade = apply_gamma_correction(upscaled, gamma=1.8)
    clahe_strong = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    high_contrast = clahe_strong.apply(gamma_fade)
    unsharp_strong = apply_unsharp_mask(high_contrast, sigma=0.8, strength=2.0)
    denoised_hc = cv2.medianBlur(unsharp_strong, 3)
    variants["high_contrast"] = deskew_image(denoised_hc)

    # 6. Slurred (for very thin cursive)
    norm_slur = normalize_illumination(upscaled)
    enh_slur = enhance_contrast(norm_slur)
    deskewed_slur = deskew_image(enh_slur)
    variants["slurred"] = slur_strokes(deskewed_slur, kernel_size=2)

    # 7. Upscaled 2x grayscale (many OCR engines perform better on larger images)
    variants["upscaled_2x"] = deskew_image(upscaled)

    return variants


def preprocess_image(image_path: str) -> np.ndarray:
    """
    Load an image from disk and apply preprocessing steps to maximise OCR
    accuracy on handwritten text.
    Returns a cleaned, binarised numpy array ready for OCR.
    """
    image = remove_colored_ruled_lines(crop_page_content(load_image(image_path)))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    normalized = normalize_background(gray)
    enhanced = enhance_contrast(normalized)
    denoised = remove_noise(enhanced)
    deskewed = deskew_image(denoised)
    binarized = binarise_image(deskewed)
    return binarized
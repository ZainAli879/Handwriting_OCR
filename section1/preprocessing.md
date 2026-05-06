Grayscale conversion reduces color variance so OCR focuses on handwriting stroke intensity instead of hue.
Contrast enhancement boosts faint strokes and makes ink stand out from paper texture.
Noise removal suppresses speckles and scan artifacts that can be mistaken for characters.
Deskewing corrects page tilt so character baselines align with expected OCR orientation.
Adaptive thresholding binarizes uneven lighting so faint handwriting remains readable.
One step considered but not included was stroke normalization.
Stroke normalization was excluded because aggressive normalization can distort irregular handwriting and harm verbatim transcription.
Additional preprocessing strategies for improved handwritten OCR accuracy:
Gamma correction brightens faint handwriting strokes, especially light pencil marks that standard preprocessing misses. By applying a gamma curve with gamma > 1 (typically 1.4-1.8), dark/faint regions are brightened nonlinearly, bringing out subtle stroke detail without saturating already-dark regions.
Unsharp masking sharpens soft handwriting edges caused by pencil lead or pen bleeding on paper. It creates a blurred copy of the image, subtracts it from the original, and adds the amplified difference back, producing crisper stroke edges that OCR engines can detect more reliably.
Bilateral filtering provides edge-preserving noise reduction that smooths homogeneous regions (blank paper areas) while maintaining sharp boundaries at stroke edges. Unlike Gaussian blur, it does not smudge character boundaries, which is critical for distinguishing thin handwriting strokes from background.
Illumination normalization corrects uneven lighting across the page caused by page curl, lamp position, or scanner bed unevenness. A large-kernel Gaussian blur estimates the background illumination map, and the original image is divided by this estimate, producing uniformly lit text regardless of original lighting gradients.
Speckle removal uses connected component analysis to find isolated noise dots from scan artifacts or JPEG compression and removes components below a minimum area threshold. This prevents OCR from misreading speckles as punctuation dots or diacritical marks.
Stroke thickening applies morphological closing (dilation followed by erosion) to expand thin handwriting strokes. Thin pencil strokes or light pen marks can fall below OCR detection thresholds; closing makes them more prominent while preserving overall character shapes.
Stroke slurring (dilation) expands stroke width for very thin or light cursive handwriting. A small rectangular kernel dilates binary strokes just enough to make each character recognizable without merging adjacent characters.
Multi-variant generation creates several differently-preprocessed copies of the same image. Different OCR engines respond differently to preprocessing trade-offs, so running multiple variants through multiple engines and selecting the best output ensemble-style significantly improves overall accuracy compared to any single pipeline.
The multi-variant approach produces these image types:
standard: Default binary pipeline for clean documents
grayscale_sharp: Contrast-enhanced grayscale with unsharp masking for OCR engines that prefer non-binary input
grayscale_thick: Stroke-thickened variant for faint or thin handwriting
binary_clean: Aggressively denoised binary for high-quality scans
high_contrast: Strong CLAHE with gamma correction for faded or light pencil text
slurred: Dilated strokes for very thin cursive writing
upscaled_2x: 2x resolution grayscale since many OCR engines benefit from higher DPI
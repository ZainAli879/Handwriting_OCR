# Handwriting OCR 

Traditional OCR pipeline plus agentic classification
Section 1 uses only classical OCR libraries (EasyOCR, PaddleOCR, Tesseract, OpenCV). No LLMs are
used for OCR extraction. Section 2 uses an LLM only for sentence classification as required.

## Requirements

- Python 3.10+.
- Install dependencies:

```bash
pip install -r requirements.txt
```

Optional PaddleOCR comparison backend:

```bash
pip install -r requirements-paddle.txt
```

## Environment variables

Section 2 requires an API key. Copy the example file and edit it:

```bash
copy .env.example .env
```

Set `OPENAI_API_KEY` in your environment or `.env` before running Section 2.

## Run by section

### Section 1: OCR

Preprocessing:

```bash
python -c "from section1.preprocessing import preprocess_image; import sys; preprocess_image(sys.argv[1])" path/to/image.png
```

OCR extraction:

```bash
python -c "from section1.ocr_pipeline import extract_text_and_sentences; import json, sys; print(json.dumps(extract_text_and_sentences(sys.argv[1]), indent=2))" path/to/image.png
```

Evaluation:

```bash
python section1/eval.py path/to/eval_input.json
```

### Section 2: Agentic sentence classification

Section 2 uses OpenAI for classification only. Example:

```bash
python -c "from section2.classifier import SentenceClassificationPipeline; p=SentenceClassificationPipeline(); print(p.classify_sentences(['I run.', 'becaus I go home and']))"
```

### Section 3: System design writeups

Section 3 is documentation only. See the markdown files in section3/.

### Section 4: Source fidelity metric

Run tests:

```bash
python -m pytest section4/tests -q
```

Quick demo:

```bash
python -c "from section4.source_fidelity import sfs; print(sfs('I SAID noo!!!', 'i said noo'))"
```

## Streamlit demo

```bash
streamlit run streamlit_app.py
```

The UI runs Section 1 by default. Use the sidebar toggles to enable Section 2 classification
and Section 4 SFS computation.

## Notes

- OCR extraction uses no LLM or vision-capable language model.
- The system preserves verbatim OCR output and does not correct spelling or grammar.
- `raw_text` keeps the full OCR output, `usable_text` filters by confidence, and `review_text`
  marks low-confidence regions without altering the recognized text.

## Tests

```bash
python run_all.py
```

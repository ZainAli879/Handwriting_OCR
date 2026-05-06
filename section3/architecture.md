# Section 3.1 End-to-End Architecture

## Components and data flow

1. `POST /images` receives an uploaded handwritten image plus a client-provided document identifier.
2. The API stores the raw file in object storage and writes a job row to a relational database with status `queued`.
3. The API publishes a job message to a queue.
4. An OCR worker pulls the job, runs the traditional OCR pipeline from `section1`, and stores:
   - raw OCR regions
   - low-confidence regions
   - extracted sentences
   - OCR confidence summary
5. The OCR worker marks the OCR stage complete and publishes a sentence-classification job.
6. A classification worker batches sentences per document, runs the Classifier Agent first, routes only `Incomplete` cases to the Embedded Sentence Agent, and stores per-sentence labels plus `agent_path`.
7. `GET /images/{document_id}` returns the document status and all stored OCR/classification outputs.

## Where OCR ends and agentic classification begins

The OCR step ends once the system has produced verbatim text regions, confidence metadata, and sentence boundaries. The agentic classification step begins only after those sentences are frozen as-written and handed to the section2 pipeline.

## Throughput target: 500 images/hour

That target is modest enough for horizontal worker scaling:

- API tier: stateless REST service behind a load balancer
- Queue: one OCR queue and one classification queue
- OCR workers: CPU-heavy pool sized for preprocessing plus OCR latency
- Classification workers: smaller pool, limited by LLM latency and rate limits
- Database: relational store for metadata and structured outputs
- Object storage: original image and optional debug artifacts

## Most likely failure points

### 1. OCR quality degradation

Detection:
- moving average of low-confidence ratio
- sudden drop in source-fidelity proxy metrics on labelled canaries
- spike in documents requiring human review

Recovery:
- alert on threshold breach
- hold rollout of preprocessing/OCR changes
- route affected documents to manual review queue
- replay recent jobs after rollback

### 2. LLM classification instability or rate limiting

Detection:
- 429 rate trend
- batch result count mismatch rate
- latency percentile growth

Recovery:
- exponential backoff with bounded retries
- per-sentence fallback for missing items
- dead-letter queue for repeated failures
- temporary worker concurrency reduction

## Real-time instrumentation for verbatim OCR quality

I would log per-document:

- OCR engine selected
- average confidence
- low-confidence ratio
- count of dropped metadata regions
- count of source-sensitive tokens preserved on canary documents

I would also maintain a small fixed canary set of hand-labelled handwritten pages and re-run them continuously in production-like conditions. If CER/WER look stable but the verbatim-preservation metric drops, that is a direct signal of silent normalization drift.

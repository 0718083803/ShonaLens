# ShonaLens WAICY Submission Report

## 1. Original project structure

- `app.py`: Gradio entry point, manifest/hash validation, NLLB translation wrapper,
  human review persistence, error analysis, summaries, exports, and charts.
- `tests/test_app.py`: helper and UI callback tests using synthetic fixtures.
- `prepare_flores_plus_sample.ipynb`: prepares the FLORES+ evaluation sample.
- `run_nllb_inference.ipynb`: creates pinned-model prediction records.
- `evaluate_shonalens.ipynb`: calculates and validates chrF results.
- `validate_flores_plus.ipynb`: validates FLORES+ data.
- `shonalens_colab_launcher.ipynb`: private/public launch workflow.
- `README.md`: setup, schemas, privacy, and launch instructions.

Important finding: the repository did not contain private Phase 2/3/4 data or the
model cache. This is appropriate for restricted FLORES+ content and is handled
through explicit unavailable-data states rather than invented results.

## 2. Audit findings

- The 15-example pilot and preliminary scores were already clearly presented as
  preliminary in the existing implementation.
- The app validated IDs, hashes, prediction counts, and chrF configuration.
- Human reviews were stored separately and aggregate exports were privacy-safe.
- Public mode protected reviews and restricted sentence content.
- The live translation UI only offered a Shona/French radio choice rather than a
  direct side-by-side comparison.
- The human review workflow lacked explicit uncertainty and optional grammar,
  cultural, and idiomatic ratings.
- Duplicate review submissions were not rejected.
- Confidence intervals were not surfaced for the 15-example pilot.
- The About section did not present the complete research, ethics, and future-work
  narrative in sufficient detail.
- The README contained a stale statement that no separate grammar rating existed,
  while the implementation already collected optional grammatical, cultural, and
  idiomatic ratings.
- The review form did not previously present a concise competency/consent
  acknowledgement in the UI.

## 3. Improvements implemented

- Added a deterministic side-by-side English to Shona and English to French callback
  and comparison controls.
- Added reproducible 5,000-resample percentile bootstrap confidence intervals to the
  evaluation dashboard.
- Added manual uncertainty marking to human reviews.
- Added optional grammatical correctness, cultural appropriateness, and idiomatic
  expression handling ratings.
- Added broader manual error categories for semantic, contextual, idiomatic, and
  cultural-context issues.
- Added practical duplicate review detection that compares ID, pseudonymous reviewer,
  ratings, categories, and comments before appending.
- Expanded the About/research presentation with methodology, model status, limitations,
  ethics, and future-work distinctions.
- Expanded README methodology and submission verification documentation.
- Added tests for side-by-side translation, bootstrap intervals, optional ratings,
  uncertainty, and duplicate prevention.
- Reconciled README human-evaluation descriptions with the current form.
- Added concise reviewer competency and consent instructions, with explicit
  uncertainty guidance.
- Clearly documented that optional dimensions are stored as individual ratings
  and are not currently part of core aggregate criterion means.
- Documented process-local rather than absolute duplicate prevention.
- Documented the private/public demonstration configuration and restricted data
  protections.

## 4. Files modified and created

- `app.py`
- `tests/test_app.py`
- `README.md`
- `SUBMISSION_REPORT.md`

No Phase 2, Phase 3, or Phase 4 experimental records were changed.

## 5. Tests executed

```text
python -m unittest discover -s tests -v
Ran 31 tests in 2.814s
OK
```

Also performed:

```text
python -m compileall -q app.py tests
python -c "... build_app(ProjectPaths(...)) ..."
```

The Python sources compile successfully. A Gradio `Blocks` instance builds
successfully with missing private data, producing the expected unavailable/error
state rather than crashing or fabricating scores.

The suite uses synthetic fixtures. It does not constitute a real FLORES+ rerun,
a real NLLB model download, or genuine human evaluation.

The independent pre-submission run also launched the app over HTTP on port 7861
with a missing private data root. It returned HTTP 200 and showed unavailable
states without displaying fabricated scores or review data. The server was stopped
after the startup check.

## 6. Research methodology improvements

- Added explicit bootstrap methodology and a 95% interval disclosure.
- Reinforced that chrF is reference overlap, not semantic correctness.
- Added uncertainty and optional cultural/linguistic dimensions to human evaluation.
- Kept existing records compatible with the six required historical rating fields.
- Kept human error categories explicitly reviewer-assigned.
- Added future research as proposed work, not reported results.

## 7. Remaining limitations

- Private experiment files and their real Phase 4 scores are not in the repository.
- A live NLLB model load was not performed because model/data artifacts are unavailable
  in this workspace.
- The reported 15-example pilot is not representative or statistically generalizable.
- Human evaluation requires real qualified reviewers; none are supplied in the repository.
- Bootstrap intervals are based on sentence scores and do not resolve paired-language
  dependence or external validity.
- Public sharing remains inappropriate for restricted data and reviewer records.
- Optional grammar, cultural-appropriateness, and idiomatic ratings are stored
  individually but are not included in the current core aggregate criterion table.
- Duplicate prevention is process-local and exact-record-based; it is not absolute
  distributed deduplication or reviewer identity verification.

## 8. Installation and execution

```text
python -m pip install -r requirements.txt
set SHONALENS_DATA_ROOT=C:\path\to\ShonaLens
set SHONALENS_PUBLIC_MODE=0
set SHONALENS_REVIEW_FILE=C:\path\to\ShonaLens\human_review\review_records.jsonl
python app.py
```

Open `http://127.0.0.1:7860`. Set `SHONALENS_REVIEW_FILE` only when a separate review
location is required. Keep `SHONALENS_PUBLIC_MODE=0` for private review features.

For a private demo, set `SHONALENS_ENABLE_REFERENCE_DISPLAY=1` only when all
operators and judges are authorized to view restricted FLORES+ references.
Otherwise leave it unset or set to `0`.

## 9. Exact live-demonstration files and artifacts

The live private demonstration requires:

- `app.py`
- `requirements.txt`
- `phase2/evaluation_sample.jsonl`
- `phase2/dataset_manifest.json`
- `phase3/predictions.jsonl`
- `phase3/inference_manifest.json`
- `phase4/evaluation_results.json`
- `phase4/evaluation_manifest.json`
- Network access or a local cache for pinned
  `facebook/nllb-200-distilled-600M` and the model revision recorded in the
  Phase 3 manifest
- A secure writable `human_review/` directory if real reviews will be collected

Not included in the repository:

- Private Phase 2/3/4 records
- Cached NLLB model weights
- Real human-evaluation records
- Reviewer consent records outside the appended JSONL

## 10. Final packaging instructions

Package source, tests, README, report, and notebooks together. Do not package or
commit restricted FLORES+ JSONL, prediction references, review JSONL, comments,
reviewer labels, Hugging Face tokens, or cached model weights. Package private
artifacts separately only where the judging environment permits authorized access.

## 11. Outstanding submission risks

- Real Phase 2/3/4 artifacts must be available at demonstration time.
- Internet/Hugging Face access or a cached pinned model is required for live translation.
- The model license and FLORES+ data terms must be checked for the intended deployment.
- Existing preliminary numerical findings must remain unmodified and clearly labeled
  as preliminary.

## Verdict

**READY WITH MINOR LIMITATIONS**

The application is internally tested and safely degrades without private data. Final
submission readiness should also be confirmed by a real private launch, real model
download/inference, and genuine qualified human review if those artifacts are
available for the demonstration.

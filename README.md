# ShonaLens Gradio research prototype

ShonaLens is a private research dashboard for exploring English→Shona and English→French translations produced by `facebook/nllb-200-distilled-600M`. It shows the validated Phase 4 corpus chrF results, supports live NLLB translation, and provides a separate workflow for human-entered Shona reviews.

The 15-example FLORES+ sample is a small pilot, not a representative or conclusive study. chrF measures character n-gram overlap with a reference, not semantic correctness, fluency, or meaning preservation. Human ratings are separate and must be entered by a reviewer.

## Project files and inspected schemas

The app was integrated against the notebook-defined schemas in:

- `prepare_flores_plus_sample.ipynb`: Phase 2 JSONL records contain `id`, `split`, `english_source`, `french_reference`, `shona_reference`, and source metadata. Manifest fields include `dataset_revision`, `selected_ids`, and `sample_file_sha256`.
- `run_nllb_inference.ipynb`: Phase 3 predictions contain `id`, `split`, `english_source`, `french_prediction`, `shona_prediction`, and `errors`. Manifest fields include `status`, `model_name`, `model_revision`, `sample_size`, `successful_records`, `failed_records`, and `predictions_file_sha256`.
- `evaluate_shonalens.ipynb`: Phase 4 results contain `corpus_chrf`, `sentence_chrf_by_id`, `metric` (including configuration/signatures/version), `revisions`, `record_count`, and `validation_status`. The manifest contains `record_counts`, `input_sha256`, revisions, and `validation_status`.

The repository workspace initially contained the notebooks, but not the Phase 2/3 data or Phase 4 result/manifest files. The app therefore reads the user's actual files at runtime, validates hashes against their manifests, and presents an explicit unavailable/error state if data is missing. Scores are not hardcoded.

## Google Colab launch

1. Upload `app.py` and `requirements.txt` to the same Colab working folder.
2. Install dependencies:

   ```python
   %pip install -r requirements.txt
   ```

3. Mount Drive:

   ```python
   from google.colab import drive
   drive.mount("/content/drive")
   ```

4. Confirm the following files exist in Drive:

   ```text
   /content/drive/MyDrive/ShonaLens/
   ├── phase2/
   │   ├── evaluation_sample.jsonl
   │   └── dataset_manifest.json
   ├── phase3/
   │   ├── predictions.jsonl
   │   └── inference_manifest.json
   └── phase4/
       ├── evaluation_results.json
       └── evaluation_manifest.json
   ```

5. Launch locally in the Colab runtime (private/local, no public link):

   ```python
   %env SHONALENS_DATA_ROOT=/content/drive/MyDrive/ShonaLens
   %run app.py
   ```

The `app.py` entry point launches locally by default (`share=False`). The separate `shonalens_colab_launcher.ipynb` offers a public share URL only after an explicit warning/confirmation. In that public mode, human review text, reference sentences, review records, and reviewer error-analysis data are disabled; the aggregate evaluation dashboard remains available. Anyone with the URL can use live translation and view aggregate results, so never enter sensitive text and do not share the URL publicly. To use different locations, set `SHONALENS_DATA_ROOT` to a directory with the same `phase2`, `phase3`, and `phase4` subdirectories. The app lazily loads the model on the first translation request. It uses CUDA/FP16 when available and CPU otherwise; the first request may take time to download/load the pinned model.

For the launcher notebook, upload `app.py`, `requirements.txt`, and the `tests/` folder to `/content`, open `shonalens_colab_launcher.ipynb` in Colab, then run its nine numbered setup/launch sections in order. Adjust data paths in the single `CONFIG` block at the start. The notebook runs synthetic tests and verifies real input hashes and ID alignment before asking for the public-link confirmation. It does not copy or modify Drive experiment files.

The saved human review JSONL is separate from completed experiment artifacts:

```text
/content/drive/MyDrive/ShonaLens/human_review/review_records.jsonl
```

Set `SHONALENS_REVIEW_FILE` to change this path. Review ratings are blank whenever a sample ID changes; old judgments are not applied automatically.

## Human Evaluation Summary

In a private session, open **Human Evaluation Summary** and refresh to calculate
aggregate statistics from saved reviews. For IDs with multiple appended review
records, the latest record in the file is used; older records remain untouched.
Calculations align reviews and Phase 4 Shona sentence-level chrF by benchmark ID.
Missing and invalid ratings are counted separately and are never treated as zero.
Error categories are counted only when reviewers recorded them; severity is not
available in the current review schema.

The current review form records `meaning_preservation`, `missing_information`,
`added_information`, `word_choice`, `naturalness`, and `overall_quality`. It does
also collect optional `grammatical_correctness`,
`cultural_appropriateness`, and `idiomatic_expression_handling` ratings. These
three optional fields are stored individually and are currently documented as
individual 1–5 judgments; they are not included in the five core criterion summary
or overall-quality mean. Reviewer-assigned categories separately cover word order,
spelling/diacritics, grammar/morphology, and other issues, including named
entities when relevant. The five core means and distributions use the first five
required fields; `overall_quality` is summarized separately and is not mixed into
those means. A benchmark example is fully evaluated only when all six required
fields have valid 1–5 ratings.

Evaluations should be completed only by people competent in the relevant English
and Shona language varieties and the cultural context. Select uncertain rather
than guessing when a judgment cannot be made reliably. The uncertainty checkbox
is retained with the review; it does not convert that judgment into a confirmed
rating. Missing and invalid values are reported separately and are never zero.
Adding fields or categories does not retroactively change old records.

The exploratory Spearman comparison uses `overall_quality` paired with Shona
sentence-level chrF by ID and is shown only when at least five valid pairs are
available. It is not causal evidence or a general performance claim.

Use **Export aggregate summary** to create JSON, CSV, and Markdown files under
`<SHONALENS_DATA_ROOT>/human_review/summary/`. Exports include only aggregate
statistics and reviewer-selected category names—not IDs, sentences, predictions,
references, comments, or reviewer labels. Existing review records are read-only
during summary calculation and export. The summary and its exports are disabled
in public mode, consistent with the app's private-review protections.

FLORES+ reference display is disabled by default. In a trusted private session only, explicitly enable:

```python
%env SHONALENS_ENABLE_REFERENCE_DISPLAY=1
```

This reveals the selected Shona reference inside a collapsed review panel. Keep access private and follow dataset access, attribution, and license requirements. Do not publish raw JSONL or review records.

## Private demonstration configuration

For a private judging demonstration, leave public sharing disabled:

```python
%env SHONALENS_PUBLIC_MODE=0
%env SHONALENS_DATA_ROOT=/content/drive/MyDrive/ShonaLens
%env SHONALENS_REVIEW_FILE=/content/drive/MyDrive/ShonaLens/human_review/review_records.jsonl
%env SHONALENS_ENABLE_REFERENCE_DISPLAY=1
```

Reference display should remain disabled unless all judges and operators are
authorized to view restricted FLORES+ text. To use public sharing, leave the
review and reference features disabled: public mode hides private datasets,
references, reviewer comments, review records, error-analysis records, and human
evaluation summaries and exports. Live translation remains available only with the
model and runtime dependencies loaded; public sharing should not be used for
sensitive text or restricted evaluation data.

Duplicate prevention is a practical, process-local exact-record check. It detects
the same ID, reviewer, ratings, categories, and comments from the same process
before appending. It is not an absolute distributed deduplication or identity
verification system.

For a local machine, install dependencies with `python -m pip install -r requirements.txt`, set `SHONALENS_DATA_ROOT` to your data folder, then run `python app.py`. Open `http://localhost:7860`.

## Tests

Run the app/helper tests without downloading the model:

```text
python -m unittest discover -s tests -v
```

The tests use synthetic records and verify the data schemas, ID alignment, input checks, Phase 4 values, translation callback behavior, and missing-file/error handling. They do not constitute a real-data rerun or human evaluation.

## Privacy and licensing

The app validates Phase 2/3 file hashes against manifests before loading records. It never writes to Phase 2, Phase 3, or Phase 4 outputs. Human reviews are appended to a separate file. Evaluation charts contain aggregate corpus scores only; error analysis shows IDs, reviewer-provided categories, and ratings without sentence text.

FLORES+ text is restricted dataset content; keep it private and follow its terms. The model card identifies the model as CC-BY-NC-4.0. Check both licenses and the underlying dataset/model terms before any redistribution or public/commercial deployment.

## Research and evaluation methodology

ShonaLens evaluates an existing `facebook/nllb-200-distilled-600M` model. It does
not train or fine-tune the foundation model and does not claim that the 15-example
pilot is representative of all English–Shona or English–French translation.

- **Dataset split:** the app expects pinned FLORES+ `devtest` records in Phase 2.
- **Alignment:** Phase 2 IDs and Phase 3 predictions are matched by ID, checked for
  duplicates, and checked against the Phase 2 manifest.
- **Integrity:** SHA-256 hashes and Phase 2/3/4 manifests are validated before
  private data or scores are loaded.
- **Automatic metric:** corpus and sentence-level chrF are read from validated
  Phase 4 output using the approved configuration. chrF is lexical overlap, not
  semantic adequacy.
- **Statistics:** the dashboard includes reproducible 5,000-resample percentile
  bootstrap confidence intervals for the sentence-level pilot. These intervals
  describe sampling variability in this pilot, not general model capability.
- **Human review:** required fields cover meaning, omissions, additions, word choice,
  naturalness, and overall quality. Optional fields cover grammar, cultural
  appropriateness, and idiomatic handling. Reviewers may mark uncertainty and
  manually assign evidence-based error categories.
- **Privacy:** private reviews contain pseudonymous labels only when the reviewer
  provides them. Public sharing disables review, reference, and individual-record views.

Do not interpret chrF differences as proof that resource availability alone explains
language performance. Larger samples and independent, qualified Shona reviewers are
required for stronger conclusions.

## Submission verification

The automated helper suite is run without downloading or invoking the translation
model. It verifies aligned IDs, invalid/missing inputs, pinned model selection,
translation callbacks, side-by-side output, Phase 4 scores, human review persistence,
duplicate prevention, uncertainty and optional ratings, category analysis, summaries,
and aggregate-only exports. Synthetic records are test fixtures only and are never
reported as human evaluation findings.

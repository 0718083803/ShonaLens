"""ShonaLens research prototype: local Gradio UI and data/model helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


MODEL_NAME = "facebook/nllb-200-distilled-600M"
SOURCE_LANGUAGE = "eng_Latn"
TARGET_LANGUAGES = {
    "Shona": ("sna_Latn", "shona_prediction"),
    "French": ("fra_Latn", "french_prediction"),
}
GENERATION_PARAMETERS = {
    "do_sample": False,
    "num_beams": 4,
    "max_new_tokens": 256,
    "early_stopping": True,
    "length_penalty": 1.0,
    "use_cache": True,
    "truncation": True,
    "max_source_length": 512,
    "padding": True,
}
EXPECTED_RECORD_COUNT = 15
EXPECTED_CHRF_CONFIGURATION = {
    "char_order": 6,
    "word_order": 0,
    "beta": 2,
    "whitespace": False,
    "lowercase": False,
}
MAX_INPUT_CHARACTERS = 5000
REVIEW_CATEGORIES = (
    "Omission",
    "Addition",
    "Meaning shift",
    "Word choice",
    "Grammar or morphology",
    "Spelling or diacritics",
    "Word order",
    "Register or naturalness",
    "Semantic error",
    "Contextual error",
    "Idiomatic-expression error",
    "Cultural-context error",
    "Unnecessary addition",
    "Other",
    "No issue noticed",
)
HUMAN_EVALUATION_CRITERIA = {
    "meaning_preservation": "Meaning preservation",
    "missing_information": "Missing information",
    "added_information": "Added information",
    "word_choice": "Word choice",
    "naturalness": "Naturalness",
}
HUMAN_OVERALL_RATING_KEY = "overall_quality"
HUMAN_OPTIONAL_EVALUATION_CRITERIA = {
    "grammatical_correctness": "Grammatical correctness",
    "cultural_appropriateness": "Cultural appropriateness",
    "idiomatic_expression_handling": "Idiomatic expression handling",
}
HUMAN_REQUIRED_RATING_FIELDS = (
    *HUMAN_EVALUATION_CRITERIA,
    HUMAN_OVERALL_RATING_KEY,
)
MIN_SPEARMAN_PAIRS = 5


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @classmethod
    def from_environment(cls) -> "ProjectPaths":
        return cls(Path(os.environ.get(
            "SHONALENS_DATA_ROOT",
            "/content/drive/MyDrive/ShonaLens",
        )))

    @property
    def phase2_jsonl(self) -> Path:
        return self.root / "phase2" / "evaluation_sample.jsonl"

    @property
    def phase2_manifest(self) -> Path:
        return self.root / "phase2" / "dataset_manifest.json"

    @property
    def phase3_jsonl(self) -> Path:
        return self.root / "phase3" / "predictions.jsonl"

    @property
    def phase3_manifest(self) -> Path:
        return self.root / "phase3" / "inference_manifest.json"

    @property
    def phase4_results(self) -> Path:
        return self.root / "phase4" / "evaluation_results.json"

    @property
    def phase4_manifest(self) -> Path:
        return self.root / "phase4" / "evaluation_manifest.json"

    @property
    def review_file(self) -> Path:
        configured = os.environ.get("SHONALENS_REVIEW_FILE")
        if configured:
            return Path(configured)
        return self.root / "human_review" / "review_records.jsonl"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Required ShonaLens file was not found: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path.name}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Required ShonaLens file was not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                raise ValueError(f"Unexpected blank line in {path.name} at line {line_number}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSONL record in {path.name} at line {line_number}"
                ) from error
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object at {path.name}:{line_number}")
            rows.append(row)
    return rows


def _verify_manifest_hash(path: Path, manifest: dict[str, Any], hash_field: str) -> str:
    actual = sha256_file(path)
    recorded = manifest.get(hash_field)
    if not isinstance(recorded, str) or not re.fullmatch(r"[0-9a-f]{64}", recorded):
        raise ValueError(f"Manifest has no valid {hash_field} for {path.name}")
    if actual != recorded:
        raise ValueError(f"SHA-256 mismatch for {path.name}; refusing to load this file")
    return actual


def load_aligned_examples(paths: ProjectPaths | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load private Phase 2/3 rows and strictly align all 15 examples by ID."""
    paths = paths or ProjectPaths.from_environment()
    phase2_manifest = read_json(paths.phase2_manifest)
    phase3_manifest = read_json(paths.phase3_manifest)
    _verify_manifest_hash(
        paths.phase2_jsonl, phase2_manifest, "sample_file_sha256"
    )
    _verify_manifest_hash(
        paths.phase3_jsonl, phase3_manifest, "predictions_file_sha256"
    )

    if phase3_manifest.get("status") != "complete":
        raise ValueError("Phase 3 inference manifest is not marked complete")
    if phase3_manifest.get("sample_size") != EXPECTED_RECORD_COUNT:
        raise ValueError("Phase 3 inference manifest does not describe 15 records")
    if phase3_manifest.get("successful_records") != EXPECTED_RECORD_COUNT:
        raise ValueError("Phase 3 manifest does not report 15 successful records")
    if phase3_manifest.get("failed_records") != 0:
        raise ValueError("Phase 3 manifest reports failed predictions")

    phase2_rows = read_jsonl(paths.phase2_jsonl)
    phase3_rows = read_jsonl(paths.phase3_jsonl)
    if len(phase2_rows) != EXPECTED_RECORD_COUNT or len(phase3_rows) != EXPECTED_RECORD_COUNT:
        raise ValueError("Phase 2 and Phase 3 must each contain exactly 15 records")

    phase2_ids = [str(row.get("id", "")) for row in phase2_rows]
    phase3_ids = [str(row.get("id", "")) for row in phase3_rows]
    if any(not sentence_id for sentence_id in phase2_ids + phase3_ids):
        raise ValueError("A Phase 2 or Phase 3 record has a missing ID")
    if len(set(phase2_ids)) != EXPECTED_RECORD_COUNT:
        raise ValueError("Phase 2 contains duplicate IDs")
    if len(set(phase3_ids)) != EXPECTED_RECORD_COUNT:
        raise ValueError("Phase 3 contains duplicate IDs")
    if set(phase2_ids) != set(phase3_ids):
        raise ValueError("Phase 2 and Phase 3 ID sets do not match")

    expected_ids = phase2_manifest.get("selected_ids")
    if not isinstance(expected_ids, list) or len(expected_ids) != EXPECTED_RECORD_COUNT:
        raise ValueError("Phase 2 manifest does not contain the expected 15 selected IDs")
    expected_ids = [str(sentence_id) for sentence_id in expected_ids]
    if len(set(expected_ids)) != EXPECTED_RECORD_COUNT:
        raise ValueError("Phase 2 manifest contains duplicate selected IDs")
    if set(expected_ids) != set(phase2_ids):
        raise ValueError("Phase 2 records do not match the manifest selected IDs")

    references_by_id = {str(row["id"]): row for row in phase2_rows}
    predictions_by_id = {str(row["id"]): row for row in phase3_rows}
    aligned: list[dict[str, Any]] = []
    for sentence_id in expected_ids:
        reference = references_by_id[sentence_id]
        prediction = predictions_by_id[sentence_id]
        if reference.get("split") != "devtest" or prediction.get("split") != "devtest":
            raise ValueError(f"Unexpected dataset split for ID {sentence_id}")
        source = reference.get("english_source")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"Missing English source for ID {sentence_id}")
        if prediction.get("english_source") != source:
            raise ValueError(f"English source mismatch for ID {sentence_id}")
        if prediction.get("errors"):
            raise ValueError(f"Phase 3 contains an inference error for ID {sentence_id}")

        record: dict[str, Any] = {
            "id": sentence_id,
            "split": "devtest",
            "english_source": source,
        }
        for field in ("shona_reference", "french_reference"):
            value = reference.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Missing {field} for ID {sentence_id}")
            record[field] = value
        for field in ("shona_prediction", "french_prediction"):
            value = prediction.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Missing {field} for ID {sentence_id}")
            record[field] = value
        aligned.append(record)

    metadata = {
        "phase2_manifest": phase2_manifest,
        "phase3_manifest": phase3_manifest,
        "ids": expected_ids,
    }
    return aligned, metadata


def load_evaluation_results(
    results_path: Path,
    expected_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Load aggregate and sentence scores, checking the Phase 4 notebook schema."""
    result = read_json(results_path)
    if result.get("validation_status") != "passed":
        raise ValueError("Phase 4 results are not marked validation_status=passed")
    if result.get("record_count") != EXPECTED_RECORD_COUNT:
        raise ValueError("Phase 4 results do not report the expected 15-record pilot")
    scores = result.get("corpus_chrf")
    sentence_scores = result.get("sentence_chrf_by_id")
    if not isinstance(scores, dict) or not isinstance(sentence_scores, dict):
        raise ValueError("Phase 4 results are missing corpus or sentence-level chrF values")
    language_keys = ("eng_Latn_to_fra_Latn", "eng_Latn_to_sna_Latn")
    for key in language_keys:
        value = scores.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Phase 4 results contain an invalid corpus score for {key}")
    sentence_ids = list(sentence_scores)
    if len(sentence_ids) != EXPECTED_RECORD_COUNT or len(set(sentence_ids)) != EXPECTED_RECORD_COUNT:
        raise ValueError("Phase 4 sentence-level scores must contain 15 unique IDs")
    if expected_ids is not None and set(sentence_ids) != set(expected_ids):
        raise ValueError("Phase 4 sentence score IDs do not match Phase 2 selected IDs")
    for sentence_id, pair in sentence_scores.items():
        if not isinstance(pair, dict) or any(
            not isinstance(pair.get(key), (int, float)) or not math.isfinite(pair[key])
            for key in language_keys
        ):
            raise ValueError(f"Invalid sentence-level chrF data for ID {sentence_id}")
    metric = result.get("metric")
    if not isinstance(metric, dict) or metric.get("name") != "chrF":
        raise ValueError("Phase 4 results do not identify the chrF metric")
    configuration = metric.get("configuration")
    if not isinstance(configuration, dict):
        raise ValueError("Phase 4 results do not contain a chrF configuration")
    if configuration != EXPECTED_CHRF_CONFIGURATION:
        raise ValueError("Phase 4 chrF configuration differs from the approved setup")
    result["metric_configuration"] = configuration
    return result


def load_evaluation_manifest(path: Path) -> dict[str, Any]:
    manifest = read_json(path)
    if manifest.get("validation_status") != "passed":
        raise ValueError("Phase 4 manifest is not marked validation_status=passed")
    record_counts = manifest.get("record_counts")
    if not isinstance(record_counts, dict) or record_counts.get("evaluated") != EXPECTED_RECORD_COUNT:
        raise ValueError("Phase 4 manifest does not report 15 evaluated records")
    return manifest


def validate_english_input(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter an English sentence to translate.")
    normalized = text.strip()
    if len(normalized) > MAX_INPUT_CHARACTERS:
        raise ValueError(
            f"Input is too long ({len(normalized)} characters); "
            f"the limit is {MAX_INPUT_CHARACTERS}."
        )
    return normalized


def percentile(values: list[float], percent: float) -> float:
    """Return a linearly interpolated percentile for an ordered numeric sample."""
    if not values:
        raise ValueError("Cannot calculate a percentile from no values")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * percent / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction)


def bootstrap_mean_confidence_interval(
    values: list[float],
    *,
    confidence: float = 0.95,
    resamples: int = 5000,
    seed: int = 2026,
) -> tuple[float, float]:
    """Compute a reproducible percentile bootstrap confidence interval."""
    if not values:
        raise ValueError("Cannot bootstrap an empty sample")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if resamples < 100:
        raise ValueError("resamples must be at least 100")
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        raise ValueError("Bootstrap sample contains no finite values")
    import random

    random_source = random.Random(seed)
    means: list[float] = []
    for _ in range(resamples):
        sample = [
            clean[random_source.randrange(len(clean))]
            for _ in range(len(clean))
        ]
        means.append(sum(sample) / len(sample))
    tail = (1.0 - confidence) * 50.0
    return percentile(means, tail), percentile(means, 100.0 - tail)


class NLLBTranslator:
    """Thin generation wrapper; model/tokenizer are loaded once by the app."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        torch_module: Any,
        device: Any,
        target_token_ids: dict[str, int],
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.torch = torch_module
        self.device = device
        self.target_token_ids = target_token_ids
        self._generation_lock = threading.Lock()

    def translate(self, text: str, target_language: str) -> str:
        if target_language not in TARGET_LANGUAGES:
            raise ValueError("Choose Shona or French as the translation target.")
        clean_text = validate_english_input(text)
        try:
            encoded = self.tokenizer(
                clean_text,
                return_tensors="pt",
                padding=True,
                truncation=False,
            )
            input_length = int(encoded["input_ids"].shape[-1])
            if input_length > GENERATION_PARAMETERS["max_source_length"]:
                raise ValueError(
                    "This input exceeds the model's 512-token source limit. "
                    "Shorten it and try again; it will not be silently truncated."
                )
            encoded = encoded.to(self.device)
            language_code = TARGET_LANGUAGES[target_language][0]
            with self._generation_lock, self.torch.inference_mode():
                generated = self.model.generate(
                    **encoded,
                    forced_bos_token_id=self.target_token_ids[language_code],
                    do_sample=GENERATION_PARAMETERS["do_sample"],
                    num_beams=GENERATION_PARAMETERS["num_beams"],
                    max_new_tokens=GENERATION_PARAMETERS["max_new_tokens"],
                    early_stopping=GENERATION_PARAMETERS["early_stopping"],
                    length_penalty=GENERATION_PARAMETERS["length_penalty"],
                    use_cache=GENERATION_PARAMETERS["use_cache"],
                )
            output = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        except ValueError:
            raise
        except Exception as error:
            raise RuntimeError(
                f"NLLB translation failed ({type(error).__name__}): {error}"
            ) from error
        if len(output) != 1 or not isinstance(output[0], str) or not output[0].strip():
            raise RuntimeError("NLLB returned an empty or invalid translation.")
        return output[0].strip()


_translator: NLLBTranslator | None = None
_translator_revision: str | None = None
_translator_load_lock = threading.Lock()
_review_write_lock = threading.Lock()


def get_model_revision(phase3_manifest_path: Path) -> str:
    manifest = read_json(phase3_manifest_path)
    revision = manifest.get("model_revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Phase 3 manifest has no valid immutable model revision")
    if manifest.get("model_name") != MODEL_NAME:
        raise ValueError("Phase 3 manifest model name does not match the ShonaLens model")
    return revision


def load_translator(model_revision: str) -> NLLBTranslator:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        revision=model_revision,
        src_lang=SOURCE_LANGUAGE,
    )
    model_kwargs: dict[str, Any] = {"revision": model_revision}
    if device.type == "cuda":
        model_kwargs["torch_dtype"] = torch.float16
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, **model_kwargs)
    model.to(device)
    model.eval()
    target_token_ids: dict[str, int] = {}
    for language_code, _ in TARGET_LANGUAGES.values():
        token_id = tokenizer.convert_tokens_to_ids(language_code)
        if token_id is None or tokenizer.convert_ids_to_tokens(token_id) != language_code:
            raise ValueError(f"Tokenizer does not recognize target code {language_code}")
        target_token_ids[language_code] = token_id
    return NLLBTranslator(model, tokenizer, torch, device, target_token_ids)


def get_translator(phase3_manifest_path: Path) -> NLLBTranslator:
    global _translator, _translator_revision
    revision = get_model_revision(phase3_manifest_path)
    with _translator_load_lock:
        if _translator is not None:
            if revision != _translator_revision:
                raise RuntimeError(
                    "A different model revision is already loaded in this process; "
                    "restart the app to change model revisions."
                )
            return _translator
        _translator = load_translator(revision)
        _translator_revision = revision
        return _translator


def translate_callback(
    text: str,
    target_language: str,
    paths: ProjectPaths | None = None,
    translator: Any | None = None,
) -> tuple[str, str]:
    """Return output and visible status; errors are never shaped as success."""
    try:
        normalized = validate_english_input(text)
        if target_language not in TARGET_LANGUAGES:
            raise ValueError("Choose Shona or French as the translation target.")
        paths = paths or ProjectPaths.from_environment()
        active_translator = translator or get_translator(paths.phase3_manifest)
        translation = active_translator.translate(normalized, target_language)
        return translation, f"Translation generated with {MODEL_NAME}."
    except (ValueError, FileNotFoundError, RuntimeError, OSError, ImportError) as error:
        return "", f"Translation error: {error}"


def translate_comparison_callback(
    text: str,
    paths: ProjectPaths | None = None,
    translator: Any | None = None,
) -> tuple[str, str, str]:
    """Translate one source into both NLLB targets for a direct side-by-side comparison."""
    try:
        normalized = validate_english_input(text)
        paths = paths or ProjectPaths.from_environment()
        active_translator = translator or get_translator(paths.phase3_manifest)
        shona = active_translator.translate(normalized, "Shona")
        french = active_translator.translate(normalized, "French")
        status = f"Generated both outputs with {MODEL_NAME}."
        return shona, french, status
    except (ValueError, FileNotFoundError, RuntimeError, OSError, ImportError) as error:
        return "", "", f"Translation error: {error}"


def load_reviews(review_file: Path) -> list[dict[str, Any]]:
    review_file = Path(review_file)
    if not review_file.exists():
        return []
    records: list[dict[str, Any]] = []
    with review_file.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                raise ValueError(f"Unexpected blank review record at line {line_number}")
            try:
                review = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid review JSON at line {line_number}") from error
            if not isinstance(review, dict):
                raise ValueError(f"Review record at line {line_number} is not an object")
            records.append(review)
    return records


def save_review(
    review_file: Path,
    sentence_id: str,
    reviewer: str,
    ratings: dict[str, Any],
    categories: list[str] | None,
    comments: str,
    uncertain_judgments: bool | list[str] | None = None,
) -> None:
    required_ratings = HUMAN_REQUIRED_RATING_FIELDS
    if not sentence_id:
        raise ValueError("Select an example before saving a review.")
    normalized_ratings: dict[str, int] = {}
    for name in required_ratings:
        value = ratings.get(name)
        try:
            numeric_value = int(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Provide a rating for {name.replace('_', ' ')}.") from error
        if numeric_value not in range(1, 6):
            raise ValueError(f"Rating for {name.replace('_', ' ')} must be between 1 and 5.")
        normalized_ratings[name] = numeric_value
    for name in HUMAN_OPTIONAL_EVALUATION_CRITERIA:
        if name not in ratings or ratings[name] is None:
            continue
        try:
            numeric_value = int(ratings[name])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Optional rating for {name.replace('_', ' ')} is invalid.") from error
        if numeric_value not in range(1, 6):
            raise ValueError(
                f"Optional rating for {name.replace('_', ' ')} must be between 1 and 5."
            )
        normalized_ratings[name] = numeric_value
    categories = categories or []
    unknown_categories = set(categories) - set(REVIEW_CATEGORIES)
    if unknown_categories:
        raise ValueError("A selected error category is not supported.")

    record = {
        "id": str(sentence_id),
        "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
        "reviewer": reviewer.strip() or None,
        "ratings": normalized_ratings,
        "error_categories": categories,
        "comments": comments.strip(),
        "uncertain_judgments": uncertain_judgments,
    }
    review_file = Path(review_file)
    review_file.parent.mkdir(parents=True, exist_ok=True)
    with _review_write_lock:
        if review_file.exists():
            for existing_line in review_file.read_text(encoding="utf-8").splitlines():
                if not existing_line.strip():
                    continue
                try:
                    existing = json.loads(existing_line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(existing, dict):
                    continue
                if (
                    str(existing.get("id", "")) == str(sentence_id)
                    and existing.get("reviewer") == record["reviewer"]
                    and existing.get("ratings") == record["ratings"]
                    and existing.get("error_categories") == record["error_categories"]
                    and str(existing.get("comments", "")) == record["comments"]
                ):
                    raise ValueError(
                        "This appears to duplicate a recent review. The existing record was not changed."
                    )
        with review_file.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            os.fsync(file.fileno())


def error_analysis_rows(reviews: list[dict[str, Any]]) -> tuple[list[list[Any]], list[tuple[str, int]]]:
    counts: dict[str, int] = {}
    latest_by_id: dict[str, dict[str, Any]] = {}
    for review in reviews:
        sentence_id = str(review.get("id", ""))
        if not sentence_id:
            continue
        latest_by_id[sentence_id] = review
        for category in review.get("error_categories", []):
            counts[category] = counts.get(category, 0) + 1
    table: list[list[Any]] = []
    for sentence_id in sorted(latest_by_id, key=lambda value: value):
        review = latest_by_id[sentence_id]
        ratings = review.get("ratings", {})
        table.append([
            sentence_id,
            ", ".join(review.get("error_categories", [])) or "Uncategorized",
            ratings.get("meaning_preservation"),
            ratings.get("missing_information"),
            ratings.get("added_information"),
            ratings.get("word_choice"),
            ratings.get("naturalness"),
            ratings.get("overall_quality"),
            review.get("reviewed_at_utc", ""),
        ])
    categories = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return table, categories


def _load_dashboard(paths: ProjectPaths) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    phase2_manifest = read_json(paths.phase2_manifest)
    phase3_manifest = read_json(paths.phase3_manifest)
    phase2_hash = _verify_manifest_hash(
        paths.phase2_jsonl, phase2_manifest, "sample_file_sha256"
    )
    phase3_hash = _verify_manifest_hash(
        paths.phase3_jsonl, phase3_manifest, "predictions_file_sha256"
    )
    expected_ids = phase2_manifest.get("selected_ids")
    if not isinstance(expected_ids, list):
        raise ValueError("Phase 2 manifest is missing selected_ids")
    result = load_evaluation_results(paths.phase4_results, [str(value) for value in expected_ids])
    manifest = load_evaluation_manifest(paths.phase4_manifest)
    manifest_inputs = manifest.get("input_sha256")
    if not isinstance(manifest_inputs, dict):
        raise ValueError("Phase 4 manifest is missing input SHA-256 metadata")
    if manifest_inputs.get("phase2_jsonl") != phase2_hash:
        raise ValueError("Phase 4 manifest references a different Phase 2 sample")
    if manifest_inputs.get("phase3_predictions_jsonl") != phase3_hash:
        raise ValueError("Phase 4 manifest references different Phase 3 predictions")
    if manifest.get("dataset_revision") != phase2_manifest.get("dataset_revision"):
        raise ValueError("Phase 4 dataset revision differs from Phase 2")
    if manifest.get("model_revision") != phase3_manifest.get("model_revision"):
        raise ValueError("Phase 4 model revision differs from Phase 3")
    output_hashes = manifest.get("output_sha256")
    if not isinstance(output_hashes, dict):
        raise ValueError("Phase 4 manifest is missing output SHA-256 metadata")
    results_hash = output_hashes.get("evaluation_results.json")
    if results_hash != sha256_file(paths.phase4_results):
        raise ValueError("Phase 4 results do not match the hash recorded in the manifest")
    result_inputs = result.get("input_sha256")
    if not isinstance(result_inputs, dict):
        raise ValueError("Phase 4 results are missing input SHA-256 metadata")
    if result_inputs.get("phase2_jsonl") != phase2_manifest.get("sample_file_sha256"):
        raise ValueError("Phase 4 results refer to a different Phase 2 sample")
    if result_inputs.get("phase3_predictions_jsonl") != phase3_manifest.get("predictions_file_sha256"):
        raise ValueError("Phase 4 results refer to different Phase 3 predictions")
    return result, phase2_manifest, phase3_manifest


def _valid_human_rating(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or not float(value).is_integer():
        return None
    rating = int(value)
    return rating if 1 <= rating <= 5 else None


def _average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and values[order[end]] == values[order[index]]:
            end += 1
        average_rank = (index + 1 + end) / 2
        for position in range(index, end):
            ranks[order[position]] = average_rank
        index = end
    return ranks


def _spearman_rho(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    left_ranks = _average_ranks(left)
    right_ranks = _average_ranks(right)
    left_mean = sum(left_ranks) / len(left_ranks)
    right_mean = sum(right_ranks) / len(right_ranks)
    covariance = sum(
        (a - left_mean) * (b - right_mean)
        for a, b in zip(left_ranks, right_ranks)
    )
    left_variance = sum((value - left_mean) ** 2 for value in left_ranks)
    right_variance = sum((value - right_mean) ** 2 for value in right_ranks)
    if left_variance == 0 or right_variance == 0:
        return None
    return covariance / math.sqrt(left_variance * right_variance)


def summarize_human_reviews(
    reviews: list[dict[str, Any]],
    expected_ids: list[str],
    shona_chrf_by_id: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calculate aggregate-only results from the latest saved review per benchmark ID."""
    normalized_ids = [str(sentence_id) for sentence_id in expected_ids]
    if len(normalized_ids) != EXPECTED_RECORD_COUNT:
        raise ValueError(f"Expected exactly {EXPECTED_RECORD_COUNT} benchmark IDs.")
    if any(not sentence_id for sentence_id in normalized_ids):
        raise ValueError("Benchmark IDs cannot be empty.")
    if len(set(normalized_ids)) != len(normalized_ids):
        raise ValueError("Benchmark IDs must be unique.")

    expected_id_set = set(normalized_ids)
    latest_by_id: dict[str, dict[str, Any]] = {}
    out_of_sample_records = 0
    for review in reviews:
        sentence_id = str(review.get("id", ""))
        if sentence_id not in expected_id_set:
            out_of_sample_records += 1
            continue
        latest_by_id[sentence_id] = review

    def field_statistics(rating_key: str, label: str) -> dict[str, Any]:
        valid_ratings: list[int] = []
        invalid_count = 0
        missing_count = 0
        distribution = {str(rating): 0 for rating in range(1, 6)}
        for sentence_id in normalized_ids:
            review = latest_by_id.get(sentence_id)
            ratings = review.get("ratings") if review else None
            if (
                not isinstance(ratings, dict)
                or rating_key not in ratings
                or ratings[rating_key] is None
            ):
                missing_count += 1
                continue
            rating = _valid_human_rating(ratings[rating_key])
            if rating is None:
                invalid_count += 1
                continue
            valid_ratings.append(rating)
            distribution[str(rating)] += 1
        return {
            "label": label,
            "mean": (
                sum(valid_ratings) / len(valid_ratings) if valid_ratings else None
            ),
            "valid_rating_count": len(valid_ratings),
            "missing_rating_count": missing_count,
            "invalid_rating_count": invalid_count,
            "distribution": distribution,
        }

    criteria = {
        rating_key: field_statistics(rating_key, label)
        for rating_key, label in HUMAN_EVALUATION_CRITERIA.items()
    }
    overall_rating = field_statistics(
        HUMAN_OVERALL_RATING_KEY, "Overall quality"
    )
    valid_rating_count = sum(
        stats["valid_rating_count"] for stats in criteria.values()
    ) + overall_rating["valid_rating_count"]

    category_counts: dict[str, int] = {}
    for review in latest_by_id.values():
        categories = review.get("error_categories")
        if not isinstance(categories, list):
            continue
        for category in {
            value.strip() for value in categories
            if isinstance(value, str) and value.strip()
        }:
            category_counts[category] = category_counts.get(category, 0) + 1
    category_rows = [
        {
            "category": category,
            "example_count": count,
            "percentage_of_sample": 100 * count / EXPECTED_RECORD_COUNT,
        }
        for category, count in sorted(
            category_counts.items(), key=lambda item: (-item[1], item[0].casefold())
        )
    ]

    aligned_chrf_by_id = {
        str(sentence_id): score
        for sentence_id, score in (shona_chrf_by_id or {}).items()
    }
    paired_chrf: list[float] = []
    paired_human: list[float] = []
    for sentence_id in normalized_ids:
        review = latest_by_id.get(sentence_id)
        ratings = review.get("ratings") if review else None
        rating = (
            _valid_human_rating(ratings.get(HUMAN_OVERALL_RATING_KEY))
            if isinstance(ratings, dict)
            else None
        )
        if rating is not None:
            score = aligned_chrf_by_id.get(sentence_id)
            if (
                not isinstance(score, bool)
                and isinstance(score, (int, float))
                and math.isfinite(score)
            ):
                paired_human.append(float(rating))
                paired_chrf.append(float(score))

    paired_count = len(paired_human)
    rho = (
        _spearman_rho(paired_chrf, paired_human)
        if paired_count >= MIN_SPEARMAN_PAIRS
        else None
    )
    if paired_count < MIN_SPEARMAN_PAIRS:
        correlation_status = (
            f"Not calculated: at least {MIN_SPEARMAN_PAIRS} valid ID-aligned pairs "
            "are required for this exploratory summary."
        )
    elif rho is None:
        correlation_status = "Not calculated: one paired variable has no rank variation."
    else:
        correlation_status = (
            "Exploratory Spearman rank correlation only; this small, single-reviewer "
            "sample cannot establish causation or generalize beyond these examples."
        )

    fully_evaluated = 0
    for sentence_id in normalized_ids:
        review = latest_by_id.get(sentence_id)
        ratings = review.get("ratings") if review else None
        if isinstance(ratings, dict) and all(
            _valid_human_rating(ratings.get(key)) is not None
            for key in HUMAN_REQUIRED_RATING_FIELDS
        ):
            fully_evaluated += 1

    summary: dict[str, Any] = {
        "sample_size": EXPECTED_RECORD_COUNT,
        "reviewed_examples": len(latest_by_id),
        "unreviewed_examples": EXPECTED_RECORD_COUNT - len(latest_by_id),
        "fully_evaluated_examples": fully_evaluated,
        "out_of_sample_review_record_count": out_of_sample_records,
        "record_selection": (
            "Latest appended review record per benchmark ID; earlier records remain unchanged."
        ),
        "criteria": criteria,
        "rating_totals": {
            "required_rating_fields_per_example": len(HUMAN_REQUIRED_RATING_FIELDS),
            "total_valid_numerical_ratings": valid_rating_count,
            "total_possible_numerical_ratings": (
                EXPECTED_RECORD_COUNT * len(HUMAN_REQUIRED_RATING_FIELDS)
            ),
        },
        "overall": {
            "rating_field": HUMAN_OVERALL_RATING_KEY,
            "label": "Overall quality",
            "scale": "out of 5",
            **overall_rating,
            "ratings_4_or_5": {
                "count": sum(
                    count for rating, count in overall_rating["distribution"].items()
                    if int(rating) >= 4
                ),
                "percentage": (
                    100 * sum(
                        count for rating, count in overall_rating["distribution"].items()
                        if int(rating) >= 4
                    ) / overall_rating["valid_rating_count"]
                    if overall_rating["valid_rating_count"] else None
                ),
                "denominator": overall_rating["valid_rating_count"],
            },
            "ratings_1_or_2": {
                "count": sum(
                    count for rating, count in overall_rating["distribution"].items()
                    if int(rating) <= 2
                ),
                "percentage": (
                    100 * sum(
                        count for rating, count in overall_rating["distribution"].items()
                        if int(rating) <= 2
                    ) / overall_rating["valid_rating_count"]
                    if overall_rating["valid_rating_count"] else None
                ),
                "denominator": overall_rating["valid_rating_count"],
            },
        },
        "error_analysis": {
            "denominator": EXPECTED_RECORD_COUNT,
            "categories": category_rows,
            "severity_recorded": False,
        },
        "automatic_evaluation_relationship": {
            "metric": "Shona sentence-level chrF",
            "human_rating_field": HUMAN_OVERALL_RATING_KEY,
            "method": "Spearman rank correlation",
            "paired_observation_count": paired_count,
            "minimum_pairs": MIN_SPEARMAN_PAIRS,
            "rho": rho,
            "status": correlation_status,
        },
        "interpretation": _human_summary_interpretation(
            criteria,
            overall_rating,
            len(latest_by_id),
            fully_evaluated,
            category_rows,
            rho,
        ),
    }
    return summary


def _human_summary_interpretation(
    criteria: dict[str, Any],
    overall_rating: dict[str, Any],
    reviewed_count: int,
    fully_evaluated: int,
    category_rows: list[dict[str, Any]],
    rho: float | None,
) -> str:
    available = [
        (key, stats["mean"])
        for key, stats in criteria.items()
        if stats["mean"] is not None
    ]
    messages = [
        f"{reviewed_count} of {EXPECTED_RECORD_COUNT} benchmark examples have saved review records; "
        f"{fully_evaluated} have valid ratings for all six fields collected by the review form."
    ]
    if overall_rating["mean"] is not None:
        messages.append(
            f"The distinct overall-quality mean is {overall_rating['mean']:.2f}/5 "
            f"from {overall_rating['valid_rating_count']} valid overall-quality ratings."
        )
    else:
        messages.append("No valid overall-quality ratings are available.")
    if available:
        top_key, top_mean = max(available, key=lambda item: item[1])
        messages.append(
            f"{criteria[top_key]['label']} has the highest observed criterion mean "
            f"({top_mean:.2f}/5) among criteria with valid ratings."
        )
    else:
        messages.append("No valid ratings are available for the five review dimensions.")
    if category_rows:
        most_frequent = category_rows[0]
        messages.append(
            f"The most frequently recorded error category is "
            f"{most_frequent['category']} ({most_frequent['example_count']} of "
            f"{EXPECTED_RECORD_COUNT} examples)."
        )
    else:
        messages.append("No error categories are recorded in the current reviews.")
    if rho is not None:
        messages.append(
            f"The ID-aligned exploratory Spearman rho is {rho:.3f}; it is descriptive, "
            "not evidence of causation or general performance."
        )
    return " ".join(messages)


def _human_summary_tables(
    summary: dict[str, Any],
) -> tuple[list[list[Any]], list[list[Any]]]:
    criterion_table: list[list[Any]] = []
    for key, criterion in summary["criteria"].items():
        criterion_table.append([
            criterion["label"],
            criterion["mean"],
            criterion["valid_rating_count"],
            criterion["missing_rating_count"],
            criterion["invalid_rating_count"],
            *[criterion["distribution"][str(rating)] for rating in range(1, 6)],
        ])
    category_table = [
        [
            row["category"],
            row["example_count"],
            round(row["percentage_of_sample"], 2),
        ]
        for row in summary["error_analysis"]["categories"]
    ]
    return criterion_table, category_table


def human_summary_charts(
    summary: dict[str, Any],
    paired_points: list[tuple[float, float]] | None = None,
) -> tuple[Any, Any, Any, Any]:
    import matplotlib.pyplot as plt

    criteria = summary["criteria"]
    labels = [value["label"] for value in criteria.values()]
    means = [value["mean"] for value in criteria.values()]
    mean_figure, mean_axis = plt.subplots(figsize=(8, 4.5))
    mean_values = [value if value is not None else 0 for value in means]
    bars = mean_axis.bar(labels, mean_values, color="#4263eb")
    mean_axis.set_ylim(0, 5)
    mean_axis.set_ylabel("Mean rating (out of 5)")
    mean_axis.set_title("Human ratings by criterion")
    mean_axis.tick_params(axis="x", rotation=20)
    mean_axis.grid(axis="y", alpha=0.2)
    mean_axis.set_axisbelow(True)
    for bar, value in zip(bars, means):
        mean_axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.08,
            f"{value:.2f}" if value is not None else "No ratings",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    mean_figure.tight_layout()

    distribution_figure, distribution_axis = plt.subplots(figsize=(8, 4.5))
    bottom = [0] * len(labels)
    palette = ["#c0392b", "#e67e22", "#f1c40f", "#2e86c1", "#148f77"]
    for rating, color in zip(range(1, 6), palette):
        counts = [
            criteria[key]["distribution"][str(rating)]
            for key in criteria
        ]
        distribution_axis.bar(
            labels, counts, bottom=bottom, label=str(rating), color=color
        )
        bottom = [current + count for current, count in zip(bottom, counts)]
    distribution_axis.set_ylabel("Valid rating count")
    distribution_axis.set_title("Rating distribution by criterion")
    distribution_axis.set_ylim(bottom=0)
    distribution_axis.tick_params(axis="x", rotation=20)
    distribution_axis.legend(title="Rating (1–5)", ncols=5)
    distribution_figure.tight_layout()

    categories = summary["error_analysis"]["categories"]
    error_figure, error_axis = plt.subplots(figsize=(8, 4.5))
    error_axis.bar(
        [row["category"] for row in categories],
        [row["example_count"] for row in categories],
        color="#0f8b6d",
    )
    error_axis.set_ylabel("Examples (of 15)")
    error_axis.set_title("Reviewer-recorded error categories")
    error_axis.tick_params(axis="x", rotation=25)
    error_axis.grid(axis="y", alpha=0.2)
    error_axis.set_axisbelow(True)
    error_figure.tight_layout()

    scatter_figure, scatter_axis = plt.subplots(figsize=(6, 4.5))
    scatter_axis.set_xlabel("Shona sentence-level chrF")
    scatter_axis.set_ylabel("Overall human rating (out of 5)")
    scatter_axis.set_title("Exploratory ID-aligned comparison")
    if paired_points:
        scatter_axis.scatter(
            [point[0] for point in paired_points],
            [point[1] for point in paired_points],
            color="#4263eb",
            alpha=0.8,
        )
    else:
        scatter_axis.text(
            0.5, 0.5, "No valid ID-aligned pairs", ha="center",
            va="center", transform=scatter_axis.transAxes,
        )
    scatter_figure.tight_layout()
    return mean_figure, distribution_figure, error_figure, scatter_figure


def _load_human_summary(
    paths: ProjectPaths,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[tuple[float, float]]]:
    if os.environ.get("SHONALENS_PUBLIC_MODE") == "1":
        raise PermissionError("Human evaluation summaries are private and disabled in public mode.")
    result, phase2_manifest, _ = _load_dashboard(paths)
    expected_ids = [str(value) for value in phase2_manifest["selected_ids"]]
    reviews = load_reviews(paths.review_file)
    latest_by_id = {
        str(review.get("id", "")): review
        for review in reviews
        if str(review.get("id", "")) in set(expected_ids)
    }
    chrf_by_id = {
        str(sentence_id): pair["eng_Latn_to_sna_Latn"]
        for sentence_id, pair in result["sentence_chrf_by_id"].items()
    }
    summary = summarize_human_reviews(
        reviews,
        expected_ids,
        chrf_by_id,
    )
    paired_points: list[tuple[float, float]] = []
    for sentence_id in expected_ids:
        review = latest_by_id.get(sentence_id)
        ratings = review.get("ratings") if review else None
        human_rating = (
            _valid_human_rating(ratings.get(HUMAN_OVERALL_RATING_KEY))
            if isinstance(ratings, dict)
            else None
        )
        if human_rating is not None:
            paired_points.append((float(chrf_by_id[sentence_id]), float(human_rating)))
    return summary, reviews, paired_points


def human_summary_callback(paths: ProjectPaths) -> tuple[Any, ...]:
    if os.environ.get("SHONALENS_PUBLIC_MODE") == "1":
        return (
            "Human evaluation summaries are private and disabled in public mode.",
            [], [], None, None, None, None,
        )
    try:
        summary, _, paired_points = _load_human_summary(paths)
        criterion_table, category_table = _human_summary_tables(summary)
        charts = human_summary_charts(summary, paired_points)
        overall = summary["overall"]
        totals = summary["rating_totals"]
        overall_text = (
            f"**Reviews:** {summary['reviewed_examples']}/{EXPECTED_RECORD_COUNT} with records · "
            f"{summary['fully_evaluated_examples']} fully evaluated across all six form fields  \n"
            f"**Overall quality:** "
            f"{overall['mean']:.2f}/5 ({overall['valid_rating_count']} valid ratings)"
            if overall["mean"] is not None else
            f"**Reviews:** {summary['reviewed_examples']}/{EXPECTED_RECORD_COUNT} with records · "
            f"{summary['fully_evaluated_examples']} fully evaluated across all six form fields  \n"
            "**Overall quality:** unavailable (no valid ratings)"
        )
        high = overall["ratings_4_or_5"]
        low = overall["ratings_1_or_2"]
        correlation = summary["automatic_evaluation_relationship"]
        if overall["valid_rating_count"]:
            overall_text += (
                f"  \nOverall-quality ratings 4–5: {high['count']} "
                f"({high['percentage']:.1f}%) · Ratings 1–2: "
                f"{low['count']} ({low['percentage']:.1f}%)"
            )
            overall_text += (
                f"  \nOverall-quality distribution (1–5): "
                + ", ".join(
                    f"{rating}: {overall['distribution'][str(rating)]}"
                    for rating in range(1, 6)
                )
            )
        overall_text += (
            f"  \nValid ratings across all six form fields: "
            f"{totals['total_valid_numerical_ratings']}/"
            f"{totals['total_possible_numerical_ratings']}"
        )
        if correlation["rho"] is not None:
            correlation_text = (
                f"**Exploratory Spearman correlation:** rho={correlation['rho']:.3f} "
                f"(n={correlation['paired_observation_count']}). "
                f"{correlation['status']}"
            )
        else:
            correlation_text = (
                f"**Exploratory Spearman correlation:** {correlation['status']}"
            )
        return (
            overall_text + "\n\n" + summary["interpretation"] + "\n\n"
            + correlation_text + "\n\n"
            "**Schema:** criterion rows are the five descriptive ratings collected by the form. "
            "Overall quality is separate and is not mixed into their means. Missing ratings are "
            "not treated as zero. No severity field is collected.",
            criterion_table,
            category_table,
            *charts,
        )
    except (ValueError, FileNotFoundError, OSError, PermissionError) as error:
        return f"Human evaluation summary unavailable: {error}", [], [], None, None, None, None


def export_human_summary(paths: ProjectPaths) -> tuple[str, str, str]:
    """Write timestamped aggregate-only JSON, CSV, and Markdown exports."""
    if os.environ.get("SHONALENS_PUBLIC_MODE") == "1":
        raise PermissionError("Human evaluation exports are disabled in public mode.")
    summary, _, _ = _load_human_summary(paths)
    export_dir = paths.root / "human_review" / "summary"
    export_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    json_path = export_dir / f"human_evaluation_summary_{timestamp}.json"
    csv_path = export_dir / f"human_evaluation_summary_{timestamp}.csv"
    markdown_path = export_dir / f"human_evaluation_report_{timestamp}.md"

    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    overall = summary["overall"]
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "row_type", "name", "mean_score_out_of_5", "valid_rating_count",
            "missing_rating_count", "invalid_rating_count", "percentage_of_15",
            "rating_1", "rating_2", "rating_3", "rating_4", "rating_5",
        ])
        writer.writerow([
            "summary", "reviewed_examples", "", summary["reviewed_examples"],
            summary["unreviewed_examples"], "", "", "", "", "", "", "",
        ])
        writer.writerow([
            "summary", "fully_evaluated_examples", "",
            summary["fully_evaluated_examples"], "", "", "", "", "", "", "", "",
        ])
        writer.writerow([
            "summary", "overall_quality_mean",
            overall["mean"],
            overall["valid_rating_count"],
            overall["missing_rating_count"],
            overall["invalid_rating_count"],
            "",
            "",
            *[overall["distribution"][str(rating)] for rating in range(1, 6)],
        ])
        writer.writerow([
            "summary", "total_valid_numerical_ratings_all_six_fields",
            "", summary["rating_totals"]["total_valid_numerical_ratings"],
            "", "", "", "", "", "", "", "",
        ])
        writer.writerow([
            "summary", "overall_quality_ratings_4_or_5",
            "", overall["ratings_4_or_5"]["count"], "",
            overall["ratings_4_or_5"]["percentage"], "", "", "", "", "",
        ])
        writer.writerow([
            "summary", "overall_quality_ratings_1_or_2",
            "", overall["ratings_1_or_2"]["count"], "", "",
            overall["ratings_1_or_2"]["percentage"], "", "", "", "", "",
        ])
        for key, criterion in summary["criteria"].items():
            writer.writerow([
                "criterion",
                HUMAN_EVALUATION_CRITERIA[key],
                criterion["mean"],
                criterion["valid_rating_count"],
                criterion["missing_rating_count"],
                criterion["invalid_rating_count"],
                "",
                *[criterion["distribution"][str(rating)] for rating in range(1, 6)],
            ])
        for category in summary["error_analysis"]["categories"]:
            writer.writerow([
                "error_category", category["category"], "", "", "", "",
                category["percentage_of_sample"], "", "", "", "", "",
            ])

    mean_text = f"{overall['mean']:.2f}/5" if overall["mean"] is not None else "unavailable"
    report_lines = [
        "# ShonaLens Human Evaluation Summary",
        "",
        f"- Reviewed benchmark examples: {summary['reviewed_examples']}/{EXPECTED_RECORD_COUNT}",
        f"- Fully evaluated examples (all six form fields): {summary['fully_evaluated_examples']}",
        f"- Overall-quality mean: {mean_text}",
        f"- Valid overall-quality ratings: {overall['valid_rating_count']}; "
        f"missing={overall['missing_rating_count']}; "
        f"invalid={overall['invalid_rating_count']}",
        f"- Valid ratings across all six fields: "
        f"{summary['rating_totals']['total_valid_numerical_ratings']}/"
        f"{summary['rating_totals']['total_possible_numerical_ratings']}",
        "- Criterion means (out of 5; overall quality reported separately):",
    ]
    for criterion in summary["criteria"].values():
        mean = f"{criterion['mean']:.2f}/5" if criterion["mean"] is not None else "unavailable"
        report_lines.append(
            f"  - {criterion['label']}: {mean}; valid={criterion['valid_rating_count']}, "
            f"missing={criterion['missing_rating_count']}, "
            f"invalid={criterion['invalid_rating_count']}"
        )
    report_lines.extend([
        f"- Overall-quality ratings scored 4 or 5: {overall['ratings_4_or_5']['count']} "
        f"({overall['ratings_4_or_5']['percentage']:.1f}%)"
        if overall["ratings_4_or_5"]["percentage"] is not None
        else "- Overall-quality ratings scored 4 or 5: unavailable",
        f"- Overall-quality ratings scored 1 or 2: {overall['ratings_1_or_2']['count']} "
        f"({overall['ratings_1_or_2']['percentage']:.1f}%)"
        if overall["ratings_1_or_2"]["percentage"] is not None
        else "- Overall-quality ratings scored 1 or 2: unavailable",
        "",
        "- Reviewer-recorded error categories:",
        *[
            f"  - {row['category']}: {row['example_count']} examples "
            f"({row['percentage_of_sample']:.1f}% of 15)"
            for row in summary["error_analysis"]["categories"]
        ],
        f"- chrF relationship: {summary['automatic_evaluation_relationship']['status']}",
        "",
        "This is an exploratory summary of one reviewer's judgments on a 15-example pilot. "
        "Missing ratings were not treated as zero; the report does not include sentence text, "
        "predictions, references, review comments, reviewer labels, or benchmark IDs.",
    ])
    markdown_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return str(json_path), str(csv_path), str(markdown_path)


def export_human_summary_callback(paths: ProjectPaths) -> tuple[Any, ...]:
    try:
        paths_to_files = export_human_summary(paths)
    except (ValueError, FileNotFoundError, OSError, PermissionError) as error:
        return None, None, None, f"Summary export failed: {error}"
    return (*paths_to_files, f"Aggregate-only files saved under {Path(paths_to_files[0]).parent}.")


def evaluation_dashboard(paths: ProjectPaths | None = None) -> tuple[str, Any]:
    """Build an aggregate-only chart; never include private sentence content."""
    import matplotlib.pyplot as plt

    paths = paths or ProjectPaths.from_environment()
    result, phase2_manifest, _ = _load_dashboard(paths)
    scores = result["corpus_chrf"]
    french = float(scores["eng_Latn_to_fra_Latn"])
    shona = float(scores["eng_Latn_to_sna_Latn"])
    metric_config = result["metric_configuration"]
    sample_size = result["record_count"]
    config_text = ", ".join(
        f"{key}={value}" for key, value in metric_config.items()
    )
    sentence_scores = result["sentence_chrf_by_id"]
    shona_sentence_scores = [
        float(pair["eng_Latn_to_sna_Latn"])
        for pair in sentence_scores.values()
    ]
    french_sentence_scores = [
        float(pair["eng_Latn_to_fra_Latn"])
        for pair in sentence_scores.values()
    ]
    french_low, french_high = bootstrap_mean_confidence_interval(
        french_sentence_scores
    )
    shona_low, shona_high = bootstrap_mean_confidence_interval(
        shona_sentence_scores
    )
    status = (
        f"**Validated Phase 4 results** · {sample_size}-example pilot · "
        f"Dataset: `{phase2_manifest.get('dataset', 'unknown')}`"
    )
    figure, axis = plt.subplots(figsize=(7, 4))
    bars = axis.bar(
        ["English → French", "English → Shona"],
        [french, shona],
        color=["#4263eb", "#0f8b6d"],
        width=0.58,
    )
    axis.set_ylim(0, 100)
    axis.set_ylabel("Corpus chrF (0–100)")
    axis.set_title("Reference character n-gram overlap")
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)
    axis.bar_label(bars, fmt="%.4f", padding=4, fontsize=11, fontweight="bold")
    figure.tight_layout()
    status += (
        f"\n\n**English → French:** {french:.4f} &nbsp; · &nbsp; "
        f"**English → Shona:** {shona:.4f}\n\n"
        f"**chrF configuration:** `{config_text}`\n\n"
        f"**Sentence-bootstrap 95% CI:** English→French "
        f"[{french_low:.4f}, {french_high:.4f}] · "
        f"English→Shona [{shona_low:.4f}, {shona_high:.4f}]\n\n"
        "_The CI uses 5,000 reproducible percentile bootstrap resamples of sentence "
        "scores and describes this pilot sample, not a population-wide estimate._\n\n"
        "chrF measures character n-gram overlap with the reference, not semantic "
        "correctness or naturalness. Scores from this 15-example pilot are "
        "exploratory; they do not prove one language is inherently harder for AI."
    )
    return status, figure


def _build_review_display(
    sentence_id: str,
    paths: ProjectPaths,
) -> tuple[str, str, str, str]:
    if os.environ.get("SHONALENS_PUBLIC_MODE") == "1":
        return "", "", "", "Human review content is disabled while public sharing is enabled."
    if not sentence_id:
        return "", "", "", "Select an example ID."
    examples, metadata = load_aligned_examples(paths)
    by_id = {row["id"]: row for row in examples}
    row = by_id.get(str(sentence_id))
    if row is None:
        raise ValueError("The selected ID is not in the validated evaluation sample.")
    allow_reference = os.environ.get("SHONALENS_ENABLE_REFERENCE_DISPLAY") == "1"
    reference = row["shona_reference"] if allow_reference else (
        "Reference display is disabled. To reveal it, enable "
        "SHONALENS_ENABLE_REFERENCE_DISPLAY=1 in a trusted, private session."
    )
    status = "Private review data loaded. Ratings are blank until you enter them."
    return row["english_source"], row["shona_prediction"], reference, status


def _save_review_callback(
    sentence_id: str,
    reviewer: str,
    meaning: Any,
    missing: Any,
    added: Any,
    word_choice: Any,
    naturalness: Any,
    overall: Any,
    categories: list[str] | None,
    comments: str,
    paths: ProjectPaths,
    consent: bool = False,
    uncertain: bool = False,
    grammatical: Any = None,
    cultural: Any = None,
    idiomatic: Any = None,
) -> str:
    if os.environ.get("SHONALENS_PUBLIC_MODE") == "1":
        return "Review saving is disabled while public sharing is enabled."
    if not consent:
        return "Review not saved: confirm the reviewer consent acknowledgement before saving."
    ratings = {
        "meaning_preservation": meaning,
        "missing_information": missing,
        "added_information": added,
        "word_choice": word_choice,
        "naturalness": naturalness,
        "overall_quality": overall,
        "grammatical_correctness": grammatical,
        "cultural_appropriateness": cultural,
        "idiomatic_expression_handling": idiomatic,
    }
    try:
        examples, _ = load_aligned_examples(paths)
        if str(sentence_id) not in {row["id"] for row in examples}:
            raise ValueError("Select an ID from the validated sample before saving.")
        save_review(
            paths.review_file,
            sentence_id,
            reviewer,
            ratings,
            categories,
            comments,
            uncertain_judgments=uncertain,
        )
    except (ValueError, FileNotFoundError, OSError) as error:
        return f"Review not saved: {error}"
    return f"Review saved separately for ID {sentence_id}."


def _refresh_error_analysis(paths: ProjectPaths) -> tuple[list[list[Any]], list[tuple[str, int]], str]:
    if os.environ.get("SHONALENS_PUBLIC_MODE") == "1":
        return [], [], "Reviewer records are hidden while public sharing is enabled."
    try:
        reviews = load_reviews(paths.review_file)
    except (ValueError, OSError) as error:
        return [], [], f"Could not load review records: {error}"
    table, categories = error_analysis_rows(reviews)
    if not reviews:
        return [], [], "No human reviews have been saved yet."
    return table, categories, f"Loaded {len(reviews)} review record(s). This view summarizes reviewer-entered data only."


APP_CSS = """
:root { --sl-ink: #17243b; --sl-muted: #61708a; --sl-accent: #4263eb; }
.gradio-container { max-width: 1180px !important; margin: auto !important; }
.shona-hero { padding: 1.5rem 1.7rem; border-radius: 18px; background: linear-gradient(120deg,#102a43,#234e70); color: white; margin-bottom: 1rem; }
.shona-hero h1 { margin: 0 0 .4rem; font-size: clamp(1.7rem,4vw,2.4rem); }
.shona-hero p { margin: 0; color: #e2edf6; }
.shona-callout { border-left: 4px solid #e0a526; padding: .8rem 1rem; background: #fff8e6; border-radius: 6px; color: #493713; }
.shona-section { color: var(--sl-muted); }
"""


def build_app(paths: ProjectPaths | None = None) -> Any:
    import gradio as gr

    paths = paths or ProjectPaths.from_environment()
    public_mode = os.environ.get("SHONALENS_PUBLIC_MODE") == "1"
    try:
        initial_evaluation_status, initial_evaluation_chart = evaluation_dashboard(paths)
    except (ValueError, FileNotFoundError, OSError) as error:
        initial_evaluation_status = f"Evaluation results unavailable: {error}"
        initial_evaluation_chart = None
    initial_review_ids: list[str] = []
    initial_review_error: str | None = None
    if public_mode:
        initial_review_error = (
            "Human review text and records are disabled while the public share link is active."
        )
    else:
        try:
            initial_review_rows, _ = load_aligned_examples(paths)
            initial_review_ids = [row["id"] for row in initial_review_rows]
        except (ValueError, FileNotFoundError, OSError) as error:
            initial_review_error = str(error)
    with gr.Blocks(
        title="ShonaLens | Translation Research",
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="emerald",
            neutral_hue="slate",
            font=[gr.themes.GoogleFont("Inter"), "Arial", "sans-serif"],
        ),
        css=APP_CSS,
    ) as demo:
        gr.HTML(
            "<div class='shona-hero'><h1>ShonaLens</h1>"
            "<p>A small, transparent study of NLLB-200 English translation into Shona and French.</p></div>"
        )
        with gr.Tabs():
            with gr.Tab("Home"):
                gr.Markdown("## Research overview")
                gr.Markdown(
                    "ShonaLens explores how one multilingual research model translates English into Shona "
                    "and French, combining reference-based chrF measurements with human review."
                )
                gr.Markdown(
                    f"**Research question**  \nHow do this model's English→Shona and English→French "
                    f"outputs compare on a matched **{EXPECTED_RECORD_COUNT}-sentence FLORES+ devtest pilot?"
                )
                gr.Markdown(
                    f"**Model:** `{MODEL_NAME}`  \n"
                    "**Language codes:** English `eng_Latn` · Shona `sna_Latn` · French `fra_Latn`  \n"
                    "**Dataset:** `openlanguagedata/flores_plus`, `devtest`; 15 aligned examples."
                )
                gr.Markdown(
                    "<div class='shona-callout'><b>Research prototype:</b> the sample is small and not "
                    "representative. Model outputs are not certified. chrF is not a semantic-quality "
                    "guarantee; human review is separate.</div>"
                )
            with gr.Tab("Translate"):
                gr.Markdown("## Live translation")
                gr.Markdown(
                    "Translate English with the Phase 3 pinned NLLB model revision. "
                    "Inference loads on the first request; GPU is used when available, otherwise CPU."
                )
                with gr.Row():
                    with gr.Column(scale=3):
                        source = gr.Textbox(
                            label="English input",
                            placeholder="Enter an English sentence…",
                            lines=5,
                            max_lines=10,
                        )
                        target = gr.Radio(
                            choices=["Shona", "French"],
                            value="Shona",
                            label="Translate into",
                        )
                        translate_button = gr.Button("Translate", variant="primary")
                    with gr.Column(scale=4):
                        translation = gr.Textbox(label="Model output", lines=5, interactive=False)
                        translation_status = gr.Markdown("Ready. Your input is sent to the local model process.")
                gr.Markdown(
                    "NLLB output can be inaccurate or incomplete. Do not treat it as professional translation."
                )
                translate_button.click(
                    fn=lambda text, language: translate_callback(text, language, paths),
                    inputs=[source, target],
                    outputs=[translation, translation_status],
                    api_name=False,
                )
                gr.Markdown("### Compare both research targets")
                comparison_button = gr.Button("Generate Shona and French comparison")
                with gr.Row():
                    shona_comparison = gr.Textbox(
                        label="English → Shona",
                        lines=5,
                        interactive=False,
                    )
                    french_comparison = gr.Textbox(
                        label="English → French",
                        lines=5,
                        interactive=False,
                    )
                comparison_status = gr.Markdown()
                comparison_button.click(
                    fn=lambda text: translate_comparison_callback(text, paths),
                    inputs=[source],
                    outputs=[shona_comparison, french_comparison, comparison_status],
                    api_name=False,
                )
            with gr.Tab("Evaluation"):
                gr.Markdown("## Reference-based evaluation")
                gr.Markdown(
                    "Scores below are read from the validated Phase 4 result file; this dashboard "
                    "does not recalculate chrF and does not display source, reference, or prediction sentences."
                )
                evaluation_status = gr.Markdown(initial_evaluation_status)
                evaluation_chart = gr.Plot(value=initial_evaluation_chart, label="Corpus chrF comparison")
                evaluation_refresh = gr.Button("Refresh evaluation results")
                evaluation_refresh.click(
                    fn=lambda: evaluation_dashboard(paths),
                    inputs=[],
                    outputs=[evaluation_status, evaluation_chart],
                    api_name=False,
                )
                gr.Markdown(
                    "Interpret scores as character n-gram similarity to the supplied reference, "
                    "not proof of meaning preservation. The two language pairs differ in linguistic "
                    "properties and this pilot cannot establish that either language is inherently harder for AI."
                )
            with gr.Tab("Human Review"):
                gr.Markdown("## Shona human review")
                gr.Markdown(
                    "**Reviewer instructions:** Complete this evaluation only if you are competent in the "
                    "relevant English and Shona content. Compare meaning, omissions, additions, word choice, "
                    "naturalness, cultural appropriateness, and the listed error categories. Use the same "
                    "1–5 scale consistently and leave optional dimensions blank if you cannot judge them."
                )
                gr.Markdown(
                    "Mark a rating as uncertain rather than guessing. Uncertainty is retained as a "
                    "review record field and does not convert an uncertain judgment into a confirmed result."
                )
                ids = gr.Dropdown(
                    choices=initial_review_ids,
                    label="Sample ID",
                    value=None,
                    interactive=True,
                )
                if initial_review_error:
                    gr.Markdown(f"**Private review data unavailable:** {initial_review_error}")
                with gr.Row():
                    review_english = gr.Textbox(label="Original English", lines=4, interactive=False)
                    review_shona = gr.Textbox(label="NLLB Shona prediction", lines=4, interactive=False)
                reference_notice = gr.Markdown(
                    "Human review content is disabled during public sharing."
                    if public_mode else
                    "Shona reference display is disabled by default. Only enable it in a trusted private session."
                )
                with gr.Accordion("Restricted Shona reference", open=False):
                    review_reference = gr.Textbox(
                        label="Professional reference (restricted FLORES+ text)",
                        lines=4,
                        interactive=False,
                    )
                review_status = gr.Markdown("Ratings are blank until you enter them.")
                rating_options = [1, 2, 3, 4, 5]
                with gr.Row():
                    meaning = gr.Dropdown(rating_options, label="Meaning preservation · 1 poor / 5 strong", value=None)
                    missing = gr.Dropdown(rating_options, label="Missing information · 1 none / 5 severe", value=None)
                with gr.Row():
                    added = gr.Dropdown(rating_options, label="Added information · 1 none / 5 severe", value=None)
                    word_choice = gr.Dropdown(rating_options, label="Word choice · 1 poor / 5 strong", value=None)
                with gr.Row():
                    naturalness = gr.Dropdown(rating_options, label="Naturalness · 1 unnatural / 5 natural", value=None)
                    overall = gr.Dropdown(rating_options, label="Overall reliability · 1 low / 5 high", value=None)
                with gr.Accordion("Optional linguistic judgments", open=False):
                    gr.Markdown(
                        "These fields are optional. Leave blank if you cannot judge them reliably."
                    )
                    with gr.Row():
                        grammatical = gr.Dropdown(
                            rating_options,
                            label="Grammatical correctness · 1 poor / 5 strong",
                            value=None,
                        )
                        cultural = gr.Dropdown(
                            rating_options,
                            label="Cultural appropriateness · 1 poor / 5 strong",
                            value=None,
                        )
                        idiomatic = gr.Dropdown(
                            rating_options,
                            label="Idiomatic expression handling · 1 poor / 5 strong",
                            value=None,
                        )
                categories = gr.CheckboxGroup(
                    choices=list(REVIEW_CATEGORIES),
                    label="Reviewer-assigned error categories",
                    info="Choose only categories you judge applicable; this list does not label examples automatically.",
                )
                reviewer = gr.Textbox(
                    label="Reviewer label (optional; pseudonym recommended)",
                    max_lines=1,
                )
                comments = gr.Textbox(label="Explanation or comments (optional)", lines=4)
                uncertain = gr.Checkbox(
                    label="I am uncertain about this judgment",
                    value=False,
                )
                consent = gr.Checkbox(
                    label="I confirm that I am competent to evaluate this content and consent to "
                          "having these ratings, categories, uncertainty markers, and comments stored "
                          "locally as private research records.",
                    value=False,
                )
                save_button = gr.Button("Save human review", variant="primary")
                save_status = gr.Markdown()

                def review_selection_changed(sentence_id: str | None) -> tuple[Any, ...]:
                    try:
                        english, prediction, reference, message = _build_review_display(
                            sentence_id or "", paths
                        )
                        return (
                            english, prediction, reference, message,
                            None, None, None, None, None, None,
                            None, None, None,
                            [], "", "", False, False,
                        )
                    except (ValueError, FileNotFoundError, OSError) as error:
                        return (
                            "", "", "", f"Could not load selected example: {error}",
                            None, None, None, None, None, None,
                            None, None, None,
                            [], "", "", False, False,
                        )

                ids.change(
                    fn=review_selection_changed,
                    inputs=[ids],
                    outputs=[
                        review_english, review_shona, review_reference, review_status,
                        meaning, missing, added, word_choice, naturalness, overall,
                        grammatical, cultural, idiomatic,
                        categories, reviewer, comments, uncertain, consent,
                    ],
                    api_name=False,
                )
                save_button.click(
                    fn=lambda sid, person, a, b, c, d, e, f, gram, cult, idiom, cats, note, unsure, acknowledged: _save_review_callback(
                        sid or "", person or "", a, b, c, d, e, f, cats, note or "", paths,
                        acknowledged, unsure, gram, cult, idiom,
                    ),
                    inputs=[
                        ids, reviewer, meaning, missing, added, word_choice,
                        naturalness, overall, grammatical, cultural, idiomatic,
                        categories, comments, uncertain, consent,
                    ],
                    outputs=[save_status],
                    api_name=False,
                )
            with gr.Tab("Human Evaluation Summary"):
                gr.Markdown("## Human evaluation summary")
                if public_mode:
                    gr.Markdown(
                        "This reviewer-derived summary and its exports are private and disabled "
                        "while public sharing is enabled."
                    )
                else:
                    gr.Markdown(
                        "Aggregates are calculated from the latest saved review per benchmark ID. "
                        "Missing ratings are not treated as zero. This view does not show comments, "
                        "reviewer labels, reference sentences, predictions, or individual IDs."
                    )
                    summary_refresh = gr.Button("Refresh human evaluation summary")
                    summary_overview = gr.Markdown()
                    summary_criteria = gr.Dataframe(
                        headers=[
                            "Criterion", "Mean (/5)", "Valid", "Missing", "Invalid",
                            "Rating 1", "Rating 2", "Rating 3", "Rating 4", "Rating 5",
                        ],
                        datatype=["str", "number", "number", "number", "number"] + ["number"] * 5,
                        interactive=False,
                        label="Criterion-level ratings",
                    )
                    summary_errors = gr.Dataframe(
                        headers=["Recorded error category", "Examples", "Percent of 15"],
                        datatype=["str", "number", "number"],
                        interactive=False,
                        label="Reviewer-recorded error categories",
                    )
                    with gr.Row():
                        summary_mean_chart = gr.Plot(label="Mean ratings")
                        summary_distribution_chart = gr.Plot(label="Rating distributions")
                    with gr.Row():
                        summary_error_chart = gr.Plot(label="Recorded error frequencies")
                        summary_correlation_chart = gr.Plot(label="Exploratory chrF comparison")
                    summary_refresh.click(
                        fn=lambda: human_summary_callback(paths),
                        inputs=[],
                        outputs=[
                            summary_overview,
                            summary_criteria,
                            summary_errors,
                            summary_mean_chart,
                            summary_distribution_chart,
                            summary_error_chart,
                            summary_correlation_chart,
                        ],
                        api_name=False,
                    )
                    gr.Markdown(
                        "Spearman correlation is exploratory, ID-aligned, and calculated only with "
                        "at least five valid pairs. It does not show that chrF causes or perfectly "
                        "captures human judgments. The five criterion ratings are meaning preservation, "
                        "missing information, added information, word choice, and naturalness. "
                        "Overall quality is a separate sixth rating and is summarized independently."
                    )
                    export_button = gr.Button("Export aggregate summary")
                    with gr.Row():
                        summary_json_file = gr.File(label="Aggregate JSON")
                        summary_csv_file = gr.File(label="Aggregate CSV")
                        summary_markdown_file = gr.File(label="Markdown report")
                    export_status = gr.Markdown()
                    export_button.click(
                        fn=lambda: export_human_summary_callback(paths),
                        inputs=[],
                        outputs=[
                            summary_json_file,
                            summary_csv_file,
                            summary_markdown_file,
                            export_status,
                        ],
                        api_name=False,
                    )
            with gr.Tab("Error Analysis"):
                gr.Markdown("## Reviewer-entered error categories")
                gr.Markdown(
                    "This view summarizes categories selected by reviewers. It does not infer errors from "
                    "chrF or automatically judge translation quality. Comments and private sentence text are not shown here."
                )
                error_status = gr.Markdown("Load saved human reviews to view this section.")
                refresh_reviews = gr.Button("Refresh review analysis")
                review_table = gr.Dataframe(
                    headers=[
                        "ID", "Reviewer categories", "Meaning", "Missing",
                        "Added", "Word choice", "Naturalness", "Overall", "Reviewed at (UTC)",
                    ],
                    datatype=["str"] * 9,
                    interactive=False,
                    label="Reviewed examples (latest review per ID)",
                )
                category_table = gr.Dataframe(
                    headers=["Reviewer-assigned category", "Review count"],
                    datatype=["str", "number"],
                    interactive=False,
                    label="Category counts",
                )
                refresh_reviews.click(
                    fn=lambda: _refresh_error_analysis(paths),
                    inputs=[],
                    outputs=[review_table, category_table, error_status],
                    api_name=False,
                )
            with gr.Tab("About"):
                gr.Markdown("## Methodology and credits")
                gr.Markdown(
                    "- **Model:** `facebook/nllb-200-distilled-600M`, using the immutable revision "
                    "recorded in the Phase 3 manifest and deterministic beam-search settings. The model "
                    "card lists CC-BY-NC-4.0; check terms before reuse.\n"
                    "- **Dataset:** FLORES+ (`openlanguagedata/flores_plus`), pinned Phase 2 revision, "
                    "15 aligned `devtest` examples. The Phase 2 manifest identifies CC BY-SA 4.0; keep "
                    "gated reference text private and respect attribution/access terms.\n"
                    "- **Metric:** SacreBLEU chrF with the configuration stored in Phase 4 output. "
                    "It measures character n-gram overlap, not meaning perfectly.\n"
                    "- **Design:** Phase 2 selects the devtest sample, Phase 3 records pinned-model "
                    "predictions, and Phase 4 validates ID alignment and reference/hypothesis integrity "
                    "before reporting chrF. ShonaLens does not retrain or fine-tune NLLB.\n"
                    "- **Statistics:** corpus and sentence scores are reported separately. Reproducible "
                    "percentile bootstrapping supplies exploratory confidence intervals for the pilot "
                    "sample; it is not a claim about all Shona or French translation.\n"
                    "- **Human review:** reviewers may mark uncertainty, rate six required and three "
                    "optional dimensions, and select manually judged error categories. Consent, bias, "
                    "reviewer expertise, and sample size limit interpretation.\n"
                    "- **Error analysis:** category counts distinguish manual reviewer labels from "
                    "automatically generated suggestions. The app does not classify any translation "
                    "error without a human record.\n"
                    "- **Ethics:** generated translations may omit, add, or distort culturally sensitive "
                    "meaning. They must not be used for medical, legal, educational, or emergency decisions "
                    "without qualified human translation and consent-based review.\n"
                    "- **Future work:** larger culturally reviewed samples, inter-rater reliability, "
                    "language-expert adjudication, cross-split evaluation, and error-stratified analysis "
                    "are proposed research directions, not reported findings.\n"
                    "- **Human review:** ratings and categories are entered by reviewers and stored "
                    "separately. The app does not fabricate judgments or represent a single reviewer as "
                    "independent expert validation.\n"
                    "- **Limitations:** 15 examples are a small exploratory pilot, not representative or "
                    "conclusive. A score difference does not prove Shona is inherently harder for AI.\n"
                    "- **AI-tool disclosure:** NLLB-200 generates translations. This app was developed "
                    "with AI coding assistance; humans remain responsible for research interpretation."
                )
                gr.Markdown(
                    "Do not launch with public sharing. Keep input JSONL files, reference text, and review "
                    "records in a trusted private environment."
                )
        gr.Markdown(
            "<div class='shona-section'>ShonaLens · Research prototype · Human review required</div>"
        )
    return demo


def main() -> None:
    demo = build_app()
    demo.launch(
        server_name="127.0.0.1",
        server_port=int(os.environ.get("PORT", "7860")),
        share=False,
        show_error=True,
    )


if __name__ == "__main__":
    main()

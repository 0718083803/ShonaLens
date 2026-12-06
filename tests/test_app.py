import hashlib
import json
import os
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import app


IDS = ["146", "309", "598", "629", "944", "533", "553", "792", "206",
       "546", "11", "491", "81", "866", "305"]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


class ShonaLensAppTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.paths = app.ProjectPaths(self.root)
        self.review_path = self.root / "human_review" / "test_reviews.jsonl"
        self.review_environment = patch.dict(
            os.environ,
            {"SHONALENS_REVIEW_FILE": str(self.review_path)},
        )
        self.review_environment.start()

    def tearDown(self):
        self.review_environment.stop()
        self.temp.cleanup()

    def write_phase2_phase3(self, reverse_predictions=False):
        phase2 = [
            {
                "id": sid,
                "split": "devtest",
                "english_source": f"synthetic source {sid}",
                "french_reference": f"synthetic French reference {sid}",
                "shona_reference": f"synthetic Shona reference {sid}",
            }
            for sid in IDS
        ]
        phase3 = [
            {
                "id": sid,
                "split": "devtest",
                "english_source": f"synthetic source {sid}",
                "french_prediction": f"synthetic French prediction {sid}",
                "shona_prediction": f"synthetic Shona prediction {sid}",
                "errors": [],
            }
            for sid in (list(reversed(IDS)) if reverse_predictions else IDS)
        ]
        write_jsonl(self.paths.phase2_jsonl, phase2)
        write_jsonl(self.paths.phase3_jsonl, phase3)
        write_json(self.paths.phase2_manifest, {
            "dataset": "openlanguagedata/flores_plus",
            "dataset_revision": "a" * 40,
            "selected_ids": IDS,
            "sample_file_sha256": app.sha256_file(self.paths.phase2_jsonl),
        })
        write_json(self.paths.phase3_manifest, {
            "status": "complete",
            "model_name": app.MODEL_NAME,
            "model_revision": "b" * 40,
            "sample_size": 15,
            "successful_records": 15,
            "failed_records": 0,
            "predictions_file_sha256": app.sha256_file(self.paths.phase3_jsonl),
            "generation_parameters": app.GENERATION_PARAMETERS,
        })

    def write_phase4(self, french=66.4755, shona=52.0189):
        sentence_scores = {
            sid: {
                "eng_Latn_to_fra_Latn": 60.0 + index,
                "eng_Latn_to_sna_Latn": 45.0 + index,
            }
            for index, sid in enumerate(IDS)
        }
        write_json(self.paths.phase4_results, {
            "corpus_chrf": {
                "eng_Latn_to_fra_Latn": french,
                "eng_Latn_to_sna_Latn": shona,
            },
            "sentence_chrf_by_id": sentence_scores,
            "metric": {
                "name": "chrF",
                "configuration": app.EXPECTED_CHRF_CONFIGURATION,
            },
            "revisions": {"dataset": "a" * 40, "model": "b" * 40},
            "input_sha256": {
                "phase2_jsonl": app.sha256_file(self.paths.phase2_jsonl),
                "phase3_predictions_jsonl": app.sha256_file(self.paths.phase3_jsonl),
            },
            "record_count": 15,
            "validation_status": "passed",
        })
        write_json(self.paths.phase4_manifest, {
            "validation_status": "passed",
            "record_counts": {"phase2": 15, "phase3": 15, "evaluated": 15},
            "input_sha256": {
                "phase2_jsonl": app.sha256_file(self.paths.phase2_jsonl),
                "phase3_predictions_jsonl": app.sha256_file(self.paths.phase3_jsonl),
            },
            "dataset_revision": "a" * 40,
            "model_revision": "b" * 40,
            "output_sha256": {
                "evaluation_results.json": app.sha256_file(self.paths.phase4_results),
            },
        })

    def summary_review(self, sentence_id, ratings=None, categories=None, **extra):
        return {
            "id": sentence_id,
            "reviewed_at_utc": "2026-01-01T00:00:00+00:00",
            "reviewer": "private-reviewer",
            "ratings": ratings or {},
            "error_categories": categories or [],
            "comments": "private review note",
            **extra,
        }

    def test_load_aligned_examples_joins_by_id(self):
        self.write_phase2_phase3(reverse_predictions=True)
        rows, metadata = app.load_aligned_examples(self.paths)
        self.assertEqual([row["id"] for row in rows], IDS)
        self.assertEqual(rows[0]["shona_prediction"], "synthetic Shona prediction 146")
        self.assertEqual(metadata["ids"], IDS)

    def test_duplicate_ids_rejected(self):
        self.write_phase2_phase3()
        predictions = app.read_jsonl(self.paths.phase3_jsonl)
        predictions[-1]["id"] = predictions[0]["id"]
        write_jsonl(self.paths.phase3_jsonl, predictions)
        self.paths.phase3_manifest.write_text(
            json.dumps({
                "status": "complete",
                "sample_size": 15,
                "successful_records": 15,
                "failed_records": 0,
                "predictions_file_sha256": app.sha256_file(self.paths.phase3_jsonl),
            }),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "duplicate IDs"):
            app.load_aligned_examples(self.paths)

    def test_empty_prediction_rejected(self):
        self.write_phase2_phase3()
        predictions = app.read_jsonl(self.paths.phase3_jsonl)
        predictions[0]["shona_prediction"] = ""
        write_jsonl(self.paths.phase3_jsonl, predictions)
        manifest = app.read_json(self.paths.phase3_manifest)
        manifest["predictions_file_sha256"] = app.sha256_file(self.paths.phase3_jsonl)
        write_json(self.paths.phase3_manifest, manifest)
        with self.assertRaisesRegex(ValueError, "Missing shona_prediction"):
            app.load_aligned_examples(self.paths)

    def test_missing_files_reported(self):
        with self.assertRaises(FileNotFoundError):
            app.load_aligned_examples(self.paths)

    def test_phase4_results_match_supplied_actual_scores(self):
        self.write_phase2_phase3()
        self.write_phase4()
        results = app.load_evaluation_results(self.paths.phase4_results, IDS)
        self.assertEqual(results["corpus_chrf"]["eng_Latn_to_fra_Latn"], 66.4755)
        self.assertEqual(results["corpus_chrf"]["eng_Latn_to_sna_Latn"], 52.0189)
        self.assertEqual(list(results["sentence_chrf_by_id"]), IDS)

    def test_evaluation_dashboard_reads_dynamic_scores(self):
        self.write_phase2_phase3()
        self.write_phase4(french=70.1234, shona=51.9876)
        status, figure = app.evaluation_dashboard(self.paths)
        self.assertIn("70.1234", status)
        self.assertIn("51.9876", status)
        self.assertIn("15-example pilot", status)
        self.assertEqual(len(figure.axes[0].patches), 2)

    def test_input_validation(self):
        with self.assertRaisesRegex(ValueError, "Enter an English sentence"):
            app.validate_english_input("   ")
        with self.assertRaisesRegex(ValueError, "too long"):
            app.validate_english_input("x" * (app.MAX_INPUT_CHARACTERS + 1))
        self.assertEqual(app.validate_english_input("  Hello.  "), "Hello.")

    def test_translation_callback_success_and_generation_selection(self):
        class FakeTranslator:
            def __init__(self):
                self.called = None

            def translate(self, text, target):
                self.called = (text, target)
                return "synthetic output"

        translator = FakeTranslator()
        output, status = app.translate_callback(
            " Hello ", "Shona", self.paths, translator=translator
        )
        self.assertEqual(output, "synthetic output")
        self.assertIn(app.MODEL_NAME, status)
        self.assertEqual(translator.called, ("Hello", "Shona"))

    def test_translation_callback_surfaces_model_errors(self):
        class FailingTranslator:
            def translate(self, text, target):
                raise RuntimeError("synthetic model failure")

        output, status = app.translate_callback(
            "Hello", "French", self.paths, translator=FailingTranslator()
        )
        self.assertEqual(output, "")
        self.assertIn("synthetic model failure", status)
        self.assertIn("Translation error", status)

    def test_side_by_side_translation_callback_returns_both_targets(self):
        class FakeTranslator:
            def translate(self, text, target):
                return "Shona output" if target == "Shona" else "French output"

        shona, french, status = app.translate_comparison_callback(
            "  Hello  ", self.paths, translator=FakeTranslator()
        )
        self.assertEqual(shona, "Shona output")
        self.assertEqual(french, "French output")
        self.assertIn("both outputs", status)

    def test_bootstrap_interval_is_reproducible_and_bounded(self):
        first = app.bootstrap_mean_confidence_interval([1.0, 2.0, 3.0, 4.0])
        second = app.bootstrap_mean_confidence_interval([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], first[1])
        self.assertGreaterEqual(first[0], 1.0)
        self.assertLessEqual(first[1], 4.0)

    def test_nllb_generation_uses_selected_target_and_deterministic_parameters(self):
        class FakeEncoding(dict):
            def __init__(self):
                super().__init__(input_ids=type("Ids", (), {"shape": (1, 4)})())

            def to(self, device):
                return self

        class FakeTokenizer:
            def __call__(self, text, **kwargs):
                self.tokenize_kwargs = kwargs
                return FakeEncoding()

            def batch_decode(self, generated, **kwargs):
                return ["synthetic translation"]

        class FakeModel:
            def generate(self, **kwargs):
                self.generation_kwargs = kwargs
                return ["generated"]

        class FakeTorch:
            @staticmethod
            def inference_mode():
                return nullcontext()

        tokenizer = FakeTokenizer()
        model = FakeModel()
        translator = app.NLLBTranslator(
            model,
            tokenizer,
            FakeTorch(),
            "cpu",
            {"sna_Latn": 42, "fra_Latn": 43},
        )
        self.assertEqual(translator.translate("Hello.", "Shona"), "synthetic translation")
        self.assertEqual(model.generation_kwargs["forced_bos_token_id"], 42)
        self.assertFalse(model.generation_kwargs["do_sample"])
        self.assertEqual(model.generation_kwargs["num_beams"], 4)
        self.assertFalse(tokenizer.tokenize_kwargs["truncation"])

    def test_model_singleton_uses_manifest_revision_once(self):
        self.write_phase2_phase3()
        app._translator = None
        app._translator_revision = None
        instance = object()
        with patch("app.load_translator", return_value=instance) as loader:
            first = app.get_translator(self.paths.phase3_manifest)
            second = app.get_translator(self.paths.phase3_manifest)
        self.assertIs(first, instance)
        self.assertIs(second, instance)
        loader.assert_called_once_with("b" * 40)
        app._translator = None
        app._translator_revision = None

    def test_reference_display_disabled_unless_explicitly_enabled(self):
        self.write_phase2_phase3()
        with patch.dict(
            "os.environ",
            {
                "SHONALENS_PUBLIC_MODE": "0",
                "SHONALENS_ENABLE_REFERENCE_DISPLAY": "0",
            },
            clear=False,
        ):
            import os
            english, prediction, reference, status = app._build_review_display("146", self.paths)
            self.assertEqual(english, "synthetic source 146")
            self.assertEqual(prediction, "synthetic Shona prediction 146")
            self.assertIn("disabled", reference)
            self.assertNotIn("synthetic Shona reference", reference)
        with patch.dict(
            "os.environ",
            {
                "SHONALENS_PUBLIC_MODE": "0",
                "SHONALENS_ENABLE_REFERENCE_DISPLAY": "1",
            },
        ):
            _, _, reference, _ = app._build_review_display("146", self.paths)
            self.assertEqual(reference, "synthetic Shona reference 146")

    def test_public_mode_disables_review_and_error_analysis_content(self):
        self.assertFalse(self.review_path.exists())
        ratings = {
            "meaning_preservation": 4,
            "missing_information": 1,
            "added_information": 1,
            "word_choice": 4,
            "naturalness": 4,
            "overall_quality": 4,
        }
        with patch.dict(
            "os.environ",
            {
                "SHONALENS_PUBLIC_MODE": "1",
                "SHONALENS_ENABLE_REFERENCE_DISPLAY": "1",
            },
        ):
            display = app._build_review_display("146", self.paths)
            self.assertEqual(display[:3], ("", "", ""))
            self.assertIn("disabled", display[3])
            self.assertNotIn("synthetic Shona reference", display[2])
            saved = app._save_review_callback(
                "146", "", 4, 1, 1, 4, 4, 4, [], "", self.paths
            )
            self.assertIn("disabled", saved)
            table, categories, status = app._refresh_error_analysis(self.paths)
            self.assertEqual(table, [])
            self.assertEqual(categories, [])
            self.assertIn("hidden", status)
        self.assertFalse(self.review_path.exists())

    def test_review_consent_is_required_for_private_saving(self):
        saved = app._save_review_callback(
            "146", "reviewer-1", 4, 1, 1, 4, 3, 4,
            ["Word choice"], "Consent test", self.paths,
            consent=False,
        )
        self.assertIn("consent", saved.lower())
        self.assertFalse(self.review_path.exists())

    def test_optional_ratings_uncertainty_and_duplicate_prevention(self):
        ratings = {
            "meaning_preservation": 4,
            "missing_information": 1,
            "added_information": 1,
            "word_choice": 4,
            "naturalness": 3,
            "overall_quality": 4,
            "grammatical_correctness": 5,
            "cultural_appropriateness": 4,
            "idiomatic_expression_handling": 3,
        }
        app.save_review(
            self.review_path,
            "146",
            "reviewer-1",
            ratings,
            ["Idiomatic-expression error"],
            "Uncertain example",
            uncertain_judgments=True,
        )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            app.save_review(
                self.review_path,
                "146",
                "reviewer-1",
                ratings,
                ["Idiomatic-expression error"],
                "Uncertain example",
                uncertain_judgments=True,
            )
        saved = app.load_reviews(self.review_path)
        self.assertEqual(len(saved), 1)
        self.assertTrue(saved[0]["uncertain_judgments"])
        self.assertEqual(saved[0]["ratings"]["grammatical_correctness"], 5)

    def test_review_ratings_required_and_saved_separately(self):
        self.assertFalse(self.review_path.exists())
        ratings = {
            "meaning_preservation": 4,
            "missing_information": 1,
            "added_information": 1,
            "word_choice": 4,
            "naturalness": 3,
            "overall_quality": 4,
        }
        review_path = self.review_path
        with self.assertRaisesRegex(ValueError, "Provide a rating"):
            app.save_review(review_path, "146", "", {}, [], "")
        app.save_review(
            review_path, "146", "reviewer-1", ratings, ["Word choice"], "Synthetic note"
        )
        reviews = app.load_reviews(review_path)
        self.assertEqual(len(reviews), 1)
        self.assertEqual(reviews[0]["ratings"], ratings)
        self.assertNotIn("shona_reference", reviews[0])

    def test_error_analysis_uses_reviewer_categories(self):
        rows, categories = app.error_analysis_rows([
            {
                "id": "146",
                "error_categories": ["Omission", "Word choice"],
                "ratings": {"overall_quality": 2},
                "reviewed_at_utc": "2026-01-01T00:00:00+00:00",
            },
        ])
        self.assertEqual(rows[0][0], "146")
        self.assertEqual(categories, [("Omission", 1), ("Word choice", 1)])

    def test_human_summary_criterion_and_overall_statistics(self):
        review = self.summary_review("146", {
            "meaning_preservation": 5,
            "missing_information": 4,
            "added_information": 3,
            "word_choice": 2,
            "naturalness": 1,
            "overall_quality": 4,
        })
        summary = app.summarize_human_reviews([review], IDS)
        criteria = summary["criteria"]
        self.assertEqual(
            [criteria[key]["mean"] for key in app.HUMAN_EVALUATION_CRITERIA],
            [5, 4, 3, 2, 1],
        )
        self.assertEqual(criteria["meaning_preservation"]["distribution"]["5"], 1)
        self.assertEqual(criteria["missing_information"]["valid_rating_count"], 1)
        self.assertEqual(criteria["missing_information"]["missing_rating_count"], 14)
        self.assertEqual(summary["rating_totals"]["total_valid_numerical_ratings"], 6)
        self.assertEqual(summary["overall"]["valid_rating_count"], 1)
        self.assertEqual(summary["overall"]["mean"], 4)
        self.assertEqual(summary["overall"]["ratings_4_or_5"], {
            "count": 1, "percentage": 100.0, "denominator": 1,
        })
        self.assertEqual(summary["overall"]["ratings_1_or_2"], {
            "count": 0, "percentage": 0.0, "denominator": 1,
        })
        self.assertEqual(summary["reviewed_examples"], 1)
        self.assertEqual(summary["fully_evaluated_examples"], 1)

    def test_human_summary_missing_and_invalid_ratings_are_distinct(self):
        summary = app.summarize_human_reviews(
            [self.summary_review("146", {
                "meaning_preservation": 0,
                "missing_information": 1,
                "added_information": 2,
                "word_choice": "4",
            })],
            IDS,
        )
        meaning = summary["criteria"]["meaning_preservation"]
        missing_information = summary["criteria"]["missing_information"]
        word_choice = summary["criteria"]["word_choice"]
        self.assertEqual(meaning["invalid_rating_count"], 1)
        self.assertEqual(meaning["missing_rating_count"], 14)
        self.assertEqual(meaning["valid_rating_count"], 0)
        self.assertEqual(missing_information["valid_rating_count"], 1)
        self.assertEqual(missing_information["missing_rating_count"], 14)
        self.assertEqual(word_choice["invalid_rating_count"], 1)
        self.assertEqual(word_choice["missing_rating_count"], 14)
        self.assertIsNone(meaning["mean"])
        self.assertEqual(summary["rating_totals"]["total_valid_numerical_ratings"], 2)
        self.assertEqual(summary["overall"]["missing_rating_count"], 15)
        self.assertIsNone(summary["overall"]["mean"])
        self.assertIsNone(summary["overall"]["ratings_4_or_5"]["percentage"])

    def test_all_six_actual_form_ratings_across_sample_are_aggregated(self):
        reviews = [
            self.summary_review(sentence_id, {
                "meaning_preservation": 1 + index % 5,
                "missing_information": 5 - index % 5,
                "added_information": 2,
                "word_choice": 3,
                "naturalness": 4,
                "overall_quality": 1 + index % 5,
            })
            for index, sentence_id in enumerate(IDS)
        ]
        summary = app.summarize_human_reviews(reviews, IDS)
        criteria = summary["criteria"]
        self.assertEqual(set(criteria), {
            "meaning_preservation", "missing_information", "added_information",
            "word_choice", "naturalness",
        })
        self.assertEqual(summary["rating_totals"], {
            "required_rating_fields_per_example": 6,
            "total_valid_numerical_ratings": 90,
            "total_possible_numerical_ratings": 90,
        })
        self.assertEqual(summary["fully_evaluated_examples"], 15)
        self.assertEqual(summary["overall"]["valid_rating_count"], 15)
        self.assertEqual(summary["overall"]["mean"], 3)
        self.assertEqual(criteria["added_information"]["mean"], 2)
        self.assertEqual(criteria["word_choice"]["distribution"]["3"], 15)

    def test_partial_review_is_not_fully_evaluated_without_all_six_scores(self):
        review = self.summary_review("146", {
            "meaning_preservation": 4,
            "missing_information": 2,
            "added_information": 1,
            "word_choice": 5,
            "naturalness": 3,
        })
        summary = app.summarize_human_reviews([review], IDS)
        self.assertEqual(summary["reviewed_examples"], 1)
        self.assertEqual(summary["fully_evaluated_examples"], 0)
        self.assertEqual(summary["overall"]["missing_rating_count"], 15)
        self.assertEqual(
            summary["criteria"]["naturalness"]["distribution"]["3"], 1
        )
        self.assertEqual(
            summary["rating_totals"]["total_valid_numerical_ratings"], 5
        )

    def test_human_summary_error_categories_use_latest_record_per_id(self):
        summary = app.summarize_human_reviews([
            self.summary_review("146", categories=["Addition"]),
            self.summary_review("146", categories=["Omission", "Omission", "Word choice"]),
            self.summary_review("309", categories=["Omission"]),
        ], IDS)
        categories = summary["error_analysis"]["categories"]
        self.assertEqual(categories, [
            {
                "category": "Omission",
                "example_count": 2,
                "percentage_of_sample": 200 / 15,
            },
            {
                "category": "Word choice",
                "example_count": 1,
                "percentage_of_sample": 100 / 15,
            },
        ])
        self.assertFalse(summary["error_analysis"]["severity_recorded"])

    def test_human_summary_correlation_aligns_by_id(self):
        reviews = [
            self.summary_review(sentence_id, {"overall_quality": rating})
            for sentence_id, rating in zip(IDS[:5], [1, 2, 3, 4, 5])
        ]
        chrf_by_id = {
            sentence_id: float(100 - rating)
            for sentence_id, rating in zip(IDS[:5], [1, 2, 3, 4, 5])
        }
        summary = app.summarize_human_reviews(
            reviews, IDS, dict(reversed(list(chrf_by_id.items())))
        )
        correlation = summary["automatic_evaluation_relationship"]
        self.assertEqual(correlation["paired_observation_count"], 5)
        self.assertAlmostEqual(correlation["rho"], -1.0)
        self.assertIn("Exploratory", correlation["status"])

    def test_human_summary_requires_five_pairs_for_correlation(self):
        reviews = [
            self.summary_review(sentence_id, {"overall_quality": 4})
            for sentence_id in IDS[:4]
        ]
        summary = app.summarize_human_reviews(
            reviews, IDS, {sentence_id: index for index, sentence_id in enumerate(IDS[:4])}
        )
        correlation = summary["automatic_evaluation_relationship"]
        self.assertEqual(correlation["paired_observation_count"], 4)
        self.assertIsNone(correlation["rho"])
        self.assertIn("at least 5", correlation["status"])

    def test_human_summary_rejects_bad_benchmark_ids(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            app.summarize_human_reviews([], IDS[:-1] + [IDS[0]])
        with self.assertRaisesRegex(ValueError, "exactly 15"):
            app.summarize_human_reviews([], IDS[:-1])

    def test_summary_exports_are_aggregate_only_and_do_not_modify_reviews(self):
        self.write_phase2_phase3()
        self.write_phase4()
        records = [
            self.summary_review(sentence_id, {
                "meaning_preservation": 4,
                "naturalness": 3,
                "overall_quality": 4,
            }, ["Omission"])
            for sentence_id in IDS
        ]
        write_jsonl(self.review_path, records)
        original_review_bytes = self.review_path.read_bytes()
        with patch.dict(os.environ, {"SHONALENS_PUBLIC_MODE": "0"}):
            exported = app.export_human_summary(self.paths)
        self.assertEqual(self.review_path.read_bytes(), original_review_bytes)
        json_path, csv_path, markdown_path = map(Path, exported)
        self.assertEqual(json_path.parent, self.root / "human_review" / "summary")
        for path in (json_path, csv_path, markdown_path):
            text = path.read_text(encoding="utf-8")
            for private_value in (
                "private-reviewer",
                "private review note",
                "synthetic source",
                "synthetic Shona prediction",
                "synthetic Shona reference",
            ):
                self.assertNotIn(private_value, text)
        exported_json = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(exported_json["reviewed_examples"], 15)
        self.assertEqual(
            exported_json["criteria"]["meaning_preservation"]["valid_rating_count"], 15
        )
        self.assertEqual(
            exported_json["rating_totals"]["total_valid_numerical_ratings"], 45
        )
        self.assertEqual(exported_json["overall"]["valid_rating_count"], 15)
        self.assertEqual(exported_json["fully_evaluated_examples"], 0)
        csv_text = csv_path.read_text(encoding="utf-8")
        self.assertIn("overall_quality_mean", csv_text)
        self.assertIn("total_valid_numerical_ratings_all_six_fields", csv_text)
        self.assertIn("ratings_4_or_5", csv_text)
        self.assertIn("error_category,Omission", csv_text)

    def test_human_summary_callback_builds_aggregate_dashboard_charts(self):
        self.write_phase2_phase3()
        self.write_phase4()
        reviews = [
            self.summary_review(sentence_id, {
                "meaning_preservation": index % 5 + 1,
                "naturalness": (index + 1) % 5 + 1,
                "overall_quality": index % 5 + 1,
            }, ["Omission"] if index < 3 else [])
            for index, sentence_id in enumerate(IDS)
        ]
        write_jsonl(self.review_path, reviews)
        with patch.dict(os.environ, {"SHONALENS_PUBLIC_MODE": "0"}):
            output = app.human_summary_callback(self.paths)
        self.assertEqual(len(output), 7)
        self.assertIn("15/15 with records", output[0])
        self.assertIn("0 fully evaluated across all six form fields", output[0])
        self.assertIn("highest observed criterion mean", output[0])
        self.assertEqual(len(output[1]), 5)
        self.assertEqual(output[2], [["Omission", 3, 20.0]])
        self.assertTrue(all(figure is not None for figure in output[3:]))
        self.assertEqual(len(output[3].axes[0].patches), 5)

    def test_human_summary_callback_reports_missing_project_files(self):
        with patch.dict(os.environ, {"SHONALENS_PUBLIC_MODE": "0"}):
            output = app.human_summary_callback(self.paths)
        self.assertIn("summary unavailable", output[0].lower())
        self.assertEqual(output[1:3], ([], []))
        self.assertEqual(output[3:], (None, None, None, None))

    def test_human_summary_is_private_in_public_mode(self):
        with patch.dict(os.environ, {"SHONALENS_PUBLIC_MODE": "1"}):
            callback_result = app.human_summary_callback(self.paths)
            self.assertIn("disabled in public mode", callback_result[0])
            self.assertEqual(callback_result[1:3], ([], []))
            with self.assertRaisesRegex(PermissionError, "disabled in public mode"):
                app.export_human_summary(self.paths)


if __name__ == "__main__":
    unittest.main()

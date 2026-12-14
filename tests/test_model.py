"""Tests for training, saving and scoring the model."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from phishguard.data import Email, label_counts
from phishguard.model import (
    ModelError,
    build_pipeline,
    evaluate,
    evidence_terms,
    load,
    save,
    score,
    top_signals,
    train,
)

PHISHING_BODY = (
    "URGENT: verify your account immediately or it will be closed. "
    "You have won a prize, claim your reward at http://bit.ly/{i} and send your bank details."
)
LEGIT_BODY = (
    "Hi team, the project notes are in the shared folder for review {i}. "
    "We meet on Thursday at three to go through the plan. Thanks, Ravi."
)


def make_emails(per_class: int = 60) -> list[Email]:
    emails = []
    for i in range(per_class):
        emails.append(Email("Verify your account now", PHISHING_BODY.format(i=i), 1, "test"))
        emails.append(Email("Sprint notes", LEGIT_BODY.format(i=i), 0, "test"))
    return emails


class TrainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.emails = make_emails()
        cls.train_rows = cls.emails[:96]
        cls.test_rows = cls.emails[96:]
        cls.result = train(cls.train_rows, cls.test_rows, compare=False)

    def test_balanced_input(self):
        self.assertEqual(label_counts(self.emails), {0: 60, 1: 60})

    def test_metrics_present(self):
        metrics = self.result.metrics
        for key in ("accuracy", "precision", "recall", "f1", "confusion_matrix", "per_source"):
            self.assertIn(key, metrics)
        self.assertGreater(metrics["accuracy"], 0.9)
        self.assertEqual(len(metrics["confusion_matrix"]), 2)

    def test_metadata(self):
        meta = self.result.metadata
        self.assertEqual(meta["model_name"], "Logistic Regression")
        self.assertEqual(meta["train_size"], 96)
        self.assertEqual(meta["test_size"], 24)

    def test_top_signals_are_filled(self):
        signals = top_signals(self.result.pipeline)
        self.assertTrue(signals["phishing"])
        self.assertIsInstance(signals["phishing"], list)

    def test_scores_a_phishing_email(self):
        verdict = score(self.result.pipeline, Email("Alert", PHISHING_BODY.format(i=1), -1))
        self.assertEqual(verdict.label, "Phishing")
        self.assertGreater(verdict.probability, 0.5)
        self.assertTrue(verdict.reasons)

    def test_scores_a_normal_email(self):
        verdict = score(self.result.pipeline, Email("Notes", LEGIT_BODY.format(i=2), -1))
        self.assertEqual(verdict.label, "Legitimate")
        self.assertLess(verdict.probability, 0.5)


class SaveLoadTest(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.joblib"
            result = train(make_emails(30)[:48], make_emails(30)[48:], compare=False)
            save(result, path)

            pipeline, metadata = load(path)
            self.assertEqual(metadata["model_name"], result.model_name)
            verdict = score(pipeline, Email("Hello", "The notes are attached for the meeting.", -1))
            self.assertIn(verdict.label, {"Phishing", "Legitimate"})

    def test_missing_model_raises(self):
        with self.assertRaises(ModelError):
            load(Path(tempfile.gettempdir()) / "not-a-real-model.joblib")

    def test_broken_file_raises(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "broken.joblib"
            path.write_text("not a model")
            with self.assertRaises(ModelError):
                load(path)


class EvaluateTest(unittest.TestCase):
    def test_evaluate_returns_errors_list(self):
        result = train(make_emails(40)[:64], make_emails(40)[64:], compare=False)
        evaluation = evaluate(result.pipeline, make_emails(10))
        self.assertIsInstance(evaluation["errors"], list)
        self.assertIn("error_count", evaluation["metrics"])


class BuildPipelineTest(unittest.TestCase):
    def test_unknown_kind(self):
        with self.assertRaises(ValueError):
            build_pipeline("tree")

    def test_evidence_terms_is_a_list(self):
        result = train(make_emails(30)[:48], make_emails(30)[48:], compare=False)
        terms = evidence_terms(result.pipeline, Email("x", PHISHING_BODY.format(i=3), -1))
        self.assertIsInstance(terms, list)


if __name__ == "__main__":
    unittest.main()

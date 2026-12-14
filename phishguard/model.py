"""Training, evaluation, saving and scoring of the phishing model."""

from __future__ import annotations

import datetime as dt
import inspect
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from . import __version__
from .data import Email
from .features import SIGNAL_NAMES, SignalExtractor, TextExtractor, explain, signals

MODEL_VERSION = 1
POSITIVE = 1


class ModelError(Exception):
    """Raised when a saved model cannot be used."""


@dataclass
class TrainingResult:
    pipeline: Pipeline
    model_name: str
    cv: dict[str, float]
    comparison: dict[str, dict[str, float]]
    metrics: dict[str, object]
    train_size: int
    test_size: int
    top_signals: dict[str, list[str]]
    errors: list[dict[str, str]] = field(default_factory=list)
    trained_at: str = ""

    @property
    def metadata(self) -> dict[str, object]:
        return {
            "model_version": MODEL_VERSION,
            "package_version": __version__,
            "sklearn_version": sklearn.__version__,
            "model_name": self.model_name,
            "trained_at": self.trained_at,
            "train_size": self.train_size,
            "test_size": self.test_size,
            "metrics": self.metrics,
            "cv": self.cv,
            "comparison": self.comparison,
            "top_signals": self.top_signals,
        }


@dataclass
class Verdict:
    label: str
    probability: float
    confidence: float
    reasons: list[str]
    signals: dict[str, float]
    evidence: list[str] = field(default_factory=list)

    @property
    def is_phishing(self) -> bool:
        return self.label == "Phishing"


def _word_branch() -> Pipeline:
    return Pipeline(
        [
            ("text", TextExtractor()),
            (
                "tfidf",
                TfidfVectorizer(
                    sublinear_tf=True,
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=40000,
                ),
            ),
        ]
    )


def _char_branch() -> Pipeline:
    return Pipeline(
        [
            ("text", TextExtractor()),
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 4),
                    sublinear_tf=True,
                    min_df=3,
                    max_features=40000,
                ),
            ),
        ]
    )


def _signal_branch() -> Pipeline:
    return Pipeline([("signals", SignalExtractor()), ("scale", StandardScaler())])


def build_pipeline(model: str = "logistic") -> Pipeline:
    """Build a fresh model pipeline. ``model`` is ``logistic`` or ``svm``."""
    features = FeatureUnion(
        [
            ("signals", _signal_branch()),
            ("words", _word_branch()),
            ("chars", _char_branch()),
        ]
    )

    if model == "logistic":
        params: dict[str, object] = {"max_iter": 2000, "class_weight": "balanced", "random_state": 42}
        # scikit-learn 1.10 renamed C to alpha (alpha = 1 / C). Support both.
        if "alpha" in inspect.signature(LogisticRegression).parameters:
            params["alpha"] = 0.25
        else:
            params["C"] = 4.0
        classifier = LogisticRegression(**params)
    elif model == "svm":
        classifier = CalibratedClassifierCV(
            LinearSVC(C=0.5, class_weight="balanced", random_state=42, max_iter=5000, tol=1e-3),
            cv=3,
            method="sigmoid",
        )
    else:
        raise ValueError(f"unknown model kind: {model}")

    return Pipeline([("features", features), ("clf", classifier)])


CANDIDATES = {"logistic": "Logistic Regression", "svm": "Linear SVM"}


def _labels(emails: list[Email]) -> np.ndarray:
    return np.array([email.label for email in emails], dtype=int)


def cross_validate_model(emails: list[Email], seeds: int = 3) -> dict[str, dict[str, float]]:
    """Compare each candidate model with k-fold cross-validation."""
    labels = _labels(emails)
    folds = StratifiedKFold(n_splits=seeds, shuffle=True, random_state=42)
    scoring = {"accuracy": "accuracy", "f1": "f1", "precision": "precision", "recall": "recall"}

    scores: dict[str, dict[str, float]] = {}
    for kind, title in CANDIDATES.items():
        pipe = build_pipeline(kind)
        result = cross_validate(pipe, emails, labels, cv=folds, scoring=scoring, n_jobs=1)
        scores[title] = {
            name: float(np.mean(result[f"test_{name}"]))
            for name in scoring
        }
        scores[title]["fit_seconds"] = float(np.mean(result["fit_time"]))
    return scores


def _branch_names(pipeline: Pipeline) -> list[str]:
    union: FeatureUnion = pipeline.named_steps["features"]
    names: list[str] = []
    for name, branch in union.transformer_list:
        if name == "signals":
            names.extend(SIGNAL_NAMES)
        else:
            names.extend(f"{name}:{token}" for token in branch.named_steps["tfidf"].get_feature_names_out())
    return names


def top_signals(pipeline: Pipeline, limit: int = 6) -> dict[str, list[str]]:
    """Show which hand-written checks the model trusts most."""
    coefficients = _coefficients(pipeline)
    if coefficients is None or len(coefficients) < len(SIGNAL_NAMES):
        return {"phishing": [], "legitimate": []}

    values = np.asarray(coefficients[: len(SIGNAL_NAMES)])
    order = np.argsort(values)
    phishing = [SIGNAL_NAMES[i].replace("_", " ") for i in order[::-1][:limit] if values[i] > 0]
    legitimate = [SIGNAL_NAMES[i].replace("_", " ") for i in order[:limit] if values[i] < 0]
    return {"phishing": phishing, "legitimate": legitimate}


def _coefficients(pipeline: Pipeline) -> np.ndarray | None:
    """Return one weight per feature, also when the model is calibrated."""
    classifier = pipeline.named_steps["clf"]
    if hasattr(classifier, "coef_"):
        return np.asarray(classifier.coef_[0])

    # CalibratedClassifierCV keeps the fitted models inside these attributes.
    for attribute in ("calibrated_classifiers_", "estimators_"):
        fitted = getattr(classifier, attribute, None)
        if not fitted:
            continue
        base = getattr(fitted[0], "estimator", fitted[0])
        if hasattr(base, "coef_"):
            return np.asarray(base.coef_[0])
    return None


def evidence_terms(pipeline: Pipeline, email: Email, limit: int = 4, min_weight: float = 0.02) -> list[str]:
    """Words in this email that pushed the model towards phishing."""
    coefficients = _coefficients(pipeline)
    if coefficients is None:
        return []
    try:
        matrix = pipeline.named_steps["features"].transform([email])
    except Exception:
        return []

    names = _branch_names(pipeline)
    if len(names) != len(coefficients):
        return []

    row = matrix.tocoo()
    scored = [(float(coefficients[index] * value), names[index]) for index, value in zip(row.col, row.data)]
    scored.sort(key=lambda item: item[0], reverse=True)

    found: list[str] = []
    for weight, name in scored:
        if weight < min_weight:
            break
        if not name.startswith("words:"):
            continue
        term = name.split(":", 1)[1].strip()
        if len(term) < 3 or term in found:
            continue
        found.append(term)
        if len(found) >= limit:
            break
    return found


def evaluate(pipeline: Pipeline, emails: list[Email]) -> dict[str, object]:
    """Score the model on unseen emails and return every number the report needs."""
    labels = _labels(emails)
    predicted = pipeline.predict(emails)
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])

    try:
        probabilities = pipeline.predict_proba(emails)[:, 1]
        auc: float | None = float(roc_auc_score(labels, probabilities))
    except (AttributeError, ValueError):
        probabilities = None
        auc = None

    with np.errstate(divide="ignore", invalid="ignore"):
        specificity = float(matrix[0, 0] / matrix[0].sum()) if matrix[0].sum() else 0.0

    metrics: dict[str, object] = {
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "roc_auc": auc,
        "specificity": specificity,
        "confusion_matrix": matrix.tolist(),
        "test_size": int(len(emails)),
        "per_source": _per_source(emails, predicted),
    }

    errors: list[dict[str, str]] = []
    for email, guess, truth in zip(emails, predicted, labels):
        if guess != truth:
            errors.append(
                {
                    "truth": email.label_name,
                    "predicted": "Phishing" if guess == 1 else "Legitimate",
                    "subject": (email.subject or "(no subject)")[:80],
                    "source": email.source,
                }
            )
    metrics["error_count"] = len(errors)
    if probabilities is not None:
        metrics["mean_phishing_probability"] = float(np.mean(probabilities))
    return {"metrics": metrics, "errors": errors}


def _per_source(emails: list[Email], predicted: np.ndarray) -> dict[str, dict[str, float]]:
    groups: dict[str, list[bool]] = {}
    for email, guess in zip(emails, predicted):
        groups.setdefault(email.source, []).append(bool(guess == email.label))
    return {
        source: {"emails": len(hits), "accuracy": round(sum(hits) / len(hits), 4)}
        for source, hits in sorted(groups.items())
    }


def train(emails_train: list[Email], emails_test: list[Email], compare: bool = True) -> TrainingResult:
    """Cross-validate the candidates, train the best, then score it on the test set."""
    if compare:
        comparison = cross_validate_model(emails_train)
        best_title = max(comparison, key=lambda title: comparison[title]["f1"])
        best_kind = next(kind for kind, title in CANDIDATES.items() if title == best_title)
    else:
        comparison = {}
        best_kind = "logistic"
        best_title = CANDIDATES[best_kind]

    pipeline = build_pipeline(best_kind)
    pipeline.fit(emails_train, _labels(emails_train))

    evaluation = evaluate(pipeline, emails_test)
    return TrainingResult(
        pipeline=pipeline,
        model_name=best_title,
        cv=comparison.get(best_title, {}),
        comparison=comparison,
        metrics=evaluation["metrics"],
        train_size=len(emails_train),
        test_size=len(emails_test),
        top_signals=top_signals(pipeline),
        errors=evaluation["errors"],
        trained_at=dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )


def save(result: TrainingResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": result.pipeline, "metadata": result.metadata}, path)
    return path


def load(path: str | Path) -> tuple[Pipeline, dict[str, object]]:
    path = Path(path)
    if not path.exists():
        raise ModelError(f"no saved model at {path}. Run: python main.py train")
    try:
        payload = joblib.load(path)
    except Exception as error:  # joblib raises many types for a broken file
        raise ModelError(f"cannot read {path.name}: {error}") from error
    if not isinstance(payload, dict) or "pipeline" not in payload:
        raise ModelError(f"{path.name} is not a PhishGuard model")
    metadata = payload.get("metadata", {})
    trained_with = metadata.get("sklearn_version")
    if trained_with and trained_with != sklearn.__version__:
        metadata["warning"] = (
            f"model was trained with scikit-learn {trained_with}, "
            f"this machine has {sklearn.__version__}; run 'python main.py train' to refresh it"
        )
    return payload["pipeline"], metadata


def score(pipeline: Pipeline, email: Email) -> Verdict:
    """Give a verdict for one email."""
    try:
        probability = float(pipeline.predict_proba([email])[0][1])
    except (AttributeError, ValueError):
        prediction = int(pipeline.predict([email])[0])
        probability = 0.9 if prediction == POSITIVE else 0.1

    label = "Phishing" if probability >= 0.5 else "Legitimate"
    confidence = probability if label == "Phishing" else 1.0 - probability
    return Verdict(
        label=label,
        probability=round(probability, 4),
        confidence=round(confidence, 4),
        reasons=explain(signals(email.subject, email.body)),
        signals=signals(email.subject, email.body),
        evidence=evidence_terms(pipeline, email) if label == "Phishing" else [],
    )


def clone_pipeline(pipeline: Pipeline) -> Pipeline:
    return clone(pipeline)

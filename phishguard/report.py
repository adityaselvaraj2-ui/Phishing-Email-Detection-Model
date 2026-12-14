"""Write the training report as Markdown, JSON and an SVG picture."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from .model import TrainingResult


def _percent(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value * 100:.2f}%"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(out)


def write_metrics(result: TrainingResult, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "model": result.metadata,
        "test_errors": result.errors,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    return path


def write_confusion_svg(matrix: list[list[int]], path: Path) -> Path:
    """Draw the 2x2 confusion matrix without any plotting library."""
    true_negative, false_positive = matrix[0][0], matrix[0][1]
    false_negative, true_positive = matrix[1][0], matrix[1][1]
    total = max(1, sum(matrix[0]) + sum(matrix[1]))

    def shade(count: int, kind: str) -> str:
        strength = count / total
        base = {"good": (34, 139, 84), "bad": (190, 45, 45)}[kind]
        blend = 0.12 + 0.75 * min(1.0, strength * 2.2)
        red = int(255 - (255 - base[0]) * blend)
        green = int(255 - (255 - base[1]) * blend)
        blue = int(255 - (255 - base[2]) * blend)
        return f"#{red:02x}{green:02x}{blue:02x}"

    def block(x: int, y: int, title: str, count: int, kind: str) -> str:
        return f"""
  <rect x="{x}" y="{y}" width="220" height="110" rx="10" fill="{shade(count, kind)}" stroke="#1b1f2a" stroke-width="1"/>
  <text x="{x + 110}" y="{y + 48}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="34" font-weight="700" fill="#ffffff">{count}</text>
  <text x="{x + 110}" y="{y + 78}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="13" fill="#ffffff">{title}</text>"""

    return _write(path, f"""<svg xmlns="http://www.w3.org/2000/svg" width="600" height="290" viewBox="0 0 600 290">
  <rect width="600" height="290" fill="#ffffff"/>
  <text x="300" y="30" text-anchor="middle" font-family="Segoe UI, Arial" font-size="17" font-weight="700" fill="#111827">Confusion matrix on the test set</text>
  <text x="300" y="50" text-anchor="middle" font-family="Segoe UI, Arial" font-size="12" fill="#4b5563">rows = true label, columns = model prediction</text>
  <text x="26" y="150" font-family="Segoe UI, Arial" font-size="12" fill="#4b5563" transform="rotate(-90 26 150)" text-anchor="middle">True label</text>
  <text x="150" y="80" text-anchor="middle" font-family="Segoe UI, Arial" font-size="13" font-weight="600" fill="#111827">Legitimate</text>
  <text x="390" y="80" text-anchor="middle" font-family="Segoe UI, Arial" font-size="13" font-weight="600" fill="#111827">Phishing</text>
  <text x="300" y="285" text-anchor="middle" font-family="Segoe UI, Arial" font-size="12" fill="#4b5563">Predicted label</text>
  <text x="42" y="150" text-anchor="middle" font-family="Segoe UI, Arial" font-size="13" font-weight="600" fill="#111827" transform="rotate(-90 42 150)">Legit</text>
  <text x="42" y="238" text-anchor="middle" font-family="Segoe UI, Arial" font-size="13" font-weight="600" fill="#111827" transform="rotate(-90 42 238)">Phish</text>
  {block(90, 92, "correct negatives", true_negative, "good")}
  {block(320, 92, "false positives", false_positive, "bad")}
  {block(90, 212, "false negatives", false_negative, "bad")}
  {block(320, 212, "correct positives", true_positive, "good")}
</svg>
""")


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def write_report(result: TrainingResult, dataset: dict[str, object], path: Path) -> Path:
    metrics = result.metrics
    matrix = metrics["confusion_matrix"]
    generated = dt.datetime.now().strftime("%d %b %Y, %H:%M")

    comparison_rows = [
        [
            title,
            _percent(stats.get("accuracy")),
            _percent(stats.get("f1")),
            _percent(stats.get("precision")),
            _percent(stats.get("recall")),
            f"{stats.get('fit_seconds', 0):.1f}s",
        ]
        for title, stats in result.comparison.items()
    ]

    source_rows = [
        [source, stats["emails"], _percent(stats["accuracy"])]
        for source, stats in metrics["per_source"].items()
    ]

    error_rows = [
        [error["subject"], error["truth"], error["predicted"], error["source"]]
        for error in result.errors[:10]
    ] or [["none", "-", "-", "-"]]

    lines = [
        "# PhishGuard - model report",
        "",
        f"Generated on {generated}.",
        "",
        "## Dataset",
        "",
        _table(
            ["Item", "Value"],
            [
                ["Emails", dataset["total"]],
                ["Phishing", dataset["phishing"]],
                ["Legitimate", dataset["legitimate"]],
                ["Training rows", result.train_size],
                ["Test rows", result.test_size],
                ["Sources", ", ".join(f"{name} ({count})" for name, count in dataset["sources"].items())],
            ],
        ),
        "",
        "The test rows are never used during training, so the numbers below are honest.",
        "",
        "## Model chosen",
        "",
        f"**{result.model_name}** was picked after 3-fold cross-validation on the training rows.",
        "",
        "| Model | Accuracy | F1 (phishing) | Precision | Recall | Fit time |",
        "|---|---|---|---|---|---|",
    ]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in comparison_rows)

    auc = metrics.get("roc_auc")
    lines += [
        "",
        "## Results on the test set",
        "",
        _table(
            ["Metric", "Value"],
            [
                ["Accuracy", _percent(metrics["accuracy"])],
                ["Precision (phishing)", _percent(metrics["precision"])],
                ["Recall (phishing)", _percent(metrics["recall"])],
                ["F1 score (phishing)", _percent(metrics["f1"])],
                ["ROC AUC", f"{auc:.4f}" if auc is not None else "-"],
                ["Specificity (legitimate)", _percent(metrics["specificity"])],
                ["Test rows", metrics["test_size"]],
            ],
        ),
        "",
        "### Confusion matrix",
        "",
        "| | Predicted legitimate | Predicted phishing |",
        "|---|---|---|",
        f"| **True legitimate** | {matrix[0][0]} | {matrix[0][1]} |",
        f"| **True phishing** | {matrix[1][0]} | {matrix[1][1]} |",
        "",
        "### Accuracy per source",
        "",
        "| Source | Test rows | Accuracy |",
        "|---|---|---|",
    ]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in source_rows)

    lines += [
        "",
        "## Strongest signals",
        "",
        "Checks that pull a verdict towards each class:",
        "",
        "- **Towards phishing:** " + ", ".join(result.top_signals["phishing"]),
        "- **Towards legitimate:** " + ", ".join(result.top_signals["legitimate"]),
        "",
        f"## Missed emails ({metrics['error_count']})",
        "",
    ]
    lines.extend("| Subject | True label | Model said | Source |" + "\n|---|---|---|---|")
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in error_rows)

    lines += [
        "",
        "## How to read this",
        "",
        "- **Precision** = of the emails marked phishing, how many were phishing.",
        "- **Recall** = of the real phishing emails, how many were caught.",
        "- A miss (false negative) is worse than a false alarm, so recall matters most.",
        "",
        "## Limits",
        "",
        "- The dataset comes from public research corpora (1998-2010 era). Modern phishing can look different.",
        "- The model reads text and links only. It does not check sender reputation or real mail headers.",
        "- Use the score as one signal, not as a final decision.",
        "",
    ]
    return _write(path, "\n".join(lines))

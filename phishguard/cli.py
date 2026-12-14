"""Command line interface for PhishGuard."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__, config, model, report, ui
from .data import DatasetError, Email, describe, load_emails, split
from .readers import EmailFileError, parse_email_text, read_email_file

MENU = """
1. Train the model
2. Show model scores
3. Check one email file
4. Run the demo on the sample emails
5. Show dataset information
0. Exit
"""


def _fail(message: str) -> int:
    print(f"\n{ui.paint('Error:', 'bold', 'red')} {message}\n")
    return 1


def _print_dataset(info: dict[str, object]) -> None:
    print(ui.heading("Dataset"))
    print(f"  Emails        {info['total']}")
    print(f"  Phishing      {info['phishing']}")
    print(f"  Legitimate    {info['legitimate']}")
    print("  Sources")
    for name, count in info["sources"].items():
        print(f"    {name:<14}{count}")


def _print_comparison(comparison: dict[str, dict[str, float]]) -> None:
    if not comparison:
        return
    rows = []
    for title, stats in comparison.items():
        rows.append(
            [
                title,
                f"{stats['accuracy'] * 100:.2f}%",
                f"{stats['f1'] * 100:.2f}%",
                f"{stats['precision'] * 100:.2f}%",
                f"{stats['recall'] * 100:.2f}%",
                f"{stats['fit_seconds']:.1f}s",
            ]
        )
    print(ui.heading("Model comparison (3-fold cross-validation)"))
    print(ui.table(rows, ["Model", "Accuracy", "F1", "Precision", "Recall", "Fit"], ["l", "r", "r", "r", "r", "r"]))


def _print_metrics(result: model.TrainingResult) -> None:
    metrics = result.metrics
    auc = metrics.get("roc_auc")
    rows = [
        ["Accuracy", f"{metrics['accuracy'] * 100:.2f}%"],
        ["Precision (phishing)", f"{metrics['precision'] * 100:.2f}%"],
        ["Recall (phishing)", f"{metrics['recall'] * 100:.2f}%"],
        ["F1 score (phishing)", f"{metrics['f1'] * 100:.2f}%"],
        ["ROC AUC", f"{auc:.4f}" if auc is not None else "-"],
        ["Specificity (legitimate)", f"{metrics['specificity'] * 100:.2f}%"],
        ["Test rows", str(metrics["test_size"])],
    ]
    print(ui.heading(f"Test results - {result.model_name}"))
    print(ui.table(rows, ["Metric", "Value"], ["l", "r"]))

    matrix = metrics["confusion_matrix"]
    print("\nConfusion matrix\n")
    print(
        ui.table(
            [
                ["True legitimate", str(matrix[0][0]), str(matrix[0][1])],
                ["True phishing", str(matrix[1][0]), str(matrix[1][1])],
            ],
            ["", "Predicted legit", "Predicted phishing"],
            ["l", "r", "r"],
        )
    )

    print("\nAccuracy per source\n")
    source_rows = [[source, str(stats["emails"]), f"{stats['accuracy'] * 100:.2f}%"] for source, stats in metrics["per_source"].items()]
    print(ui.table(source_rows, ["Source", "Rows", "Accuracy"], ["l", "r", "r"]))

    if result.top_signals["phishing"]:
        print("\nSignals that point to phishing\n")
        print("  " + ", ".join(result.top_signals["phishing"]))
        print("\nSignals that point to legitimate mail\n")
        print("  " + ", ".join(result.top_signals["legitimate"]))
    print()


def _load_model() -> tuple[object, dict[str, object]]:
    pipeline, metadata = model.load(config.MODEL_FILE)
    warning = metadata.get("warning")
    if warning:
        print(ui.paint(f"Note: {warning}", "yellow"))
    return pipeline, metadata


def _ensure_model(auto_train: bool = True):
    """Load the saved model, or train a new one when none exists."""
    try:
        return _load_model()
    except model.ModelError as error:
        if not auto_train:
            raise
        print(f"{error}\nNo saved model yet. Training one now, this takes about a minute ...")
        emails = load_emails(config.DATA_FILE)
        train_emails, test_emails = split(emails, config.TEST_SIZE, config.SEED)
        result = model.train(train_emails, test_emails)
        model.save(result, config.MODEL_FILE)
        info = describe(emails)
        report.write_report(result, info, config.REPORT_DIR / "model-report.md")
        report.write_metrics(result, config.REPORT_DIR / "metrics.json")
        report.write_confusion_svg(result.metrics["confusion_matrix"], config.REPORT_DIR / "confusion-matrix.svg")
        print(f"Trained {result.model_name}: accuracy {result.metrics['accuracy'] * 100:.2f}% on the test set.\n")
        return result.pipeline, result.metadata


def _bar(probability: float, width: int = 28) -> str:
    filled = int(round(probability * width))
    colour = "red" if probability >= 0.5 else "green"
    return ui.paint("=" * filled, colour) + ui.paint("." * (width - filled), "grey")


def print_verdict(email: Email, verdict: model.Verdict, source: str = "") -> None:
    label = ui.paint(verdict.label.upper(), "bold", "red" if verdict.is_phishing else "green")
    print(f"\n  {ui.bold('Verdict:')} {label}   {verdict.confidence * 100:.1f}% confidence")
    print(f"  Phishing chance: {verdict.probability * 100:.1f}%  [{_bar(verdict.probability)}]")
    if email.subject:
        print(f"  Subject: {email.subject[:90]}")
    if source:
        print(f"  File: {source}")
    print("\n  Why:")
    for reason in verdict.reasons[:6]:
        print(f"   - {reason}")
    if verdict.evidence:
        print(f"\n  Words the model links to phishing: {', '.join(verdict.evidence)}")
    print()


def cmd_train(args: argparse.Namespace) -> int:
    print(ui.bold(f"PhishGuard {__version__} - training"))
    try:
        emails = load_emails(args.data)
    except DatasetError as error:
        return _fail(str(error))

    info = describe(emails)
    _print_dataset(info)
    train_emails, test_emails = split(emails, args.test_size, config.SEED)
    print(f"\n  Training rows {len(train_emails)}   Test rows {len(test_emails)}")
    print("\n  Cross-validating and fitting, please wait ...")

    started = time.perf_counter()
    try:
        result = model.train(train_emails, test_emails, compare=not args.fast)
    except Exception as error:  # keep the CLI friendly, show the real cause
        return _fail(f"training failed: {error}")
    elapsed = time.perf_counter() - started

    _print_comparison(result.comparison)
    _print_metrics(result)

    model_path = model.save(result, args.model or config.MODEL_FILE)
    report_dir = Path(args.reports) if args.reports else config.REPORT_DIR
    report.write_report(result, info, report_dir / "model-report.md")
    report.write_metrics(result, report_dir / "metrics.json")
    report.write_confusion_svg(result.metrics["confusion_matrix"], report_dir / "confusion-matrix.svg")

    print(ui.heading("Saved"))
    print(f"  Model    {model_path}")
    print(f"  Report   {report_dir / 'model-report.md'}")
    print(f"  Metrics  {report_dir / 'metrics.json'}")
    print(f"  Chart    {report_dir / 'confusion-matrix.svg'}")
    print(f"  Time     {elapsed:.1f}s")
    print(f"\n  Next: {ui.bold('python main.py predict samples/phishing-login.eml')}\n")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    try:
        pipeline, _ = _ensure_model()
        emails = load_emails(config.DATA_FILE)
    except (model.ModelError, DatasetError) as error:
        return _fail(str(error))

    _, test_emails = split(emails, config.TEST_SIZE, config.SEED)
    evaluation = model.evaluate(pipeline, test_emails)
    metrics = evaluation["metrics"]

    print(ui.heading("Model scores on the held-out test set"))
    rows = [
        ["Accuracy", f"{metrics['accuracy'] * 100:.2f}%"],
        ["Precision (phishing)", f"{metrics['precision'] * 100:.2f}%"],
        ["Recall (phishing)", f"{metrics['recall'] * 100:.2f}%"],
        ["F1 score", f"{metrics['f1'] * 100:.2f}%"],
        ["ROC AUC", f"{metrics['roc_auc']:.4f}" if metrics['roc_auc'] is not None else "-"],
        ["Missed phishing emails", str(metrics["confusion_matrix"][1][0])],
        ["False alarms", str(metrics["confusion_matrix"][0][1])],
        ["Test rows", str(metrics["test_size"])],
    ]
    print(ui.table(rows, ["Metric", "Value"], ["l", "r"]))
    print()
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    if args.text:
        email = parse_email_text(args.text)
    elif args.file:
        try:
            email = read_email_file(args.file)
        except EmailFileError as error:
            return _fail(str(error))
    else:
        return _fail("give a file: python main.py predict samples/phishing-login.eml")

    try:
        pipeline, _ = _ensure_model()
    except (model.ModelError, DatasetError) as error:
        return _fail(str(error))

    verdict = model.score(pipeline, email)
    if args.json:
        payload = {
            "verdict": verdict.label,
            "phishing_probability": verdict.probability,
            "confidence": verdict.confidence,
            "reasons": verdict.reasons,
            "signals": verdict.signals,
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(ui.bold("PhishGuard - email check"))
    if args.file:
        print(f"  File: {args.file}")
    print_verdict(email, verdict)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    samples = sorted(config.SAMPLES_DIR.glob("*.eml"))
    if not samples:
        return _fail(f"no sample emails found in {config.SAMPLES_DIR}")

    try:
        pipeline, metadata = _ensure_model()
    except (model.ModelError, DatasetError) as error:
        return _fail(str(error))

    print(ui.bold(f"PhishGuard {__version__} - demo"))
    print(f"  Model: {metadata.get('model_name', 'unknown')}  trained {metadata.get('trained_at', '?')}")

    results = []
    for path in samples:
        try:
            email = read_email_file(path)
        except EmailFileError as error:
            print(f"  skip {path.name}: {error}")
            continue
        verdict = model.score(pipeline, email)
        results.append((path, email, verdict))

    rows = []
    for path, email, verdict in results:
        rows.append([path.name, verdict.label, f"{verdict.probability * 100:.1f}%"])
    print()
    print(ui.table(rows, ["Sample", "Verdict", "Phishing chance"], ["l", "l", "r"]))

    for path, email, verdict in results:
        print(ui.paint(f"\n{path.name}", "bold"))
        print_verdict(email, verdict)

    report_path = config.REPORT_DIR / "demo-report.md"
    lines = ["# PhishGuard - demo report", "", f"Model: {metadata.get('model_name', 'unknown')}", ""]
    lines.append("| Sample | Verdict | Phishing chance |")
    lines.append("|---|---|---|")
    for path, _, verdict in results:
        lines.append(f"| {path.name} | {verdict.label} | {verdict.probability * 100:.1f}% |")
    lines.append("")
    for path, email, verdict in results:
        lines.append(f"## {path.name}")
        lines.append("")
        lines.append(f"- Subject: {email.subject or '(none)'}")
        lines.append(f"- Verdict: **{verdict.label}** ({verdict.confidence * 100:.1f}% confidence)")
        for reason in verdict.reasons:
            lines.append(f"- {reason}")
        if verdict.evidence:
            lines.append(f"- Model words: {', '.join(verdict.evidence)}")
        lines.append("")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n  Report written to {report_path}\n")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    try:
        emails = load_emails(args.data)
    except DatasetError as error:
        return _fail(str(error))
    info = describe(emails)
    _print_dataset(info)
    print(f"  File          {Path(args.data).resolve()}")
    print(f"\n  Use 'python main.py train' to train a new model.\n")
    return 0


def interactive(parser: argparse.ArgumentParser) -> int:
    """Plain menu for a double-click, so the window does not close at once."""
    while True:
        print(ui.bold(f"\nPhishGuard {__version__} - phishing email detection"))
        print(ui.rule(52))
        print(MENU)
        try:
            choice = input("Choose a number: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return 0

        try:
            if choice == "1":
                cmd_train(parser.parse_args(["train"]))
            elif choice == "2":
                cmd_evaluate(parser.parse_args(["evaluate"]))
            elif choice == "3":
                path = input("Path to the email file: ").strip().strip('"')
                if path:
                    cmd_predict(parser.parse_args(["predict", path]))
                else:
                    print("  No path given.")
            elif choice == "4":
                cmd_demo(parser.parse_args(["demo"]))
            elif choice == "5":
                cmd_info(parser.parse_args(["info"]))
            elif choice in {"0", "q", "quit", "exit"}:
                print("Bye.")
                return 0
            else:
                print("  Please type a number from the list.")
        except KeyboardInterrupt:
            print("\nStopped.")


def _pause() -> None:
    try:
        input("\nPress Enter to close this window.")
    except (EOFError, KeyboardInterrupt):
        pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="PhishGuard - train and run a phishing email detection model.",
        epilog="Run with no arguments to get a menu.",
    )
    parser.add_argument("--version", action="version", version=f"PhishGuard {__version__}")
    parser.add_argument("--no-color", action="store_true", help="turn off colours")

    subparsers = parser.add_subparsers(dest="command")

    train_parser = subparsers.add_parser("train", help="train the model and write the report")
    train_parser.add_argument("--data", default=str(config.DATA_FILE), help="training CSV")
    train_parser.add_argument("--test-size", type=float, default=config.TEST_SIZE, help="share of rows held back for testing")
    train_parser.add_argument("--model", default=None, help="where to save the model")
    train_parser.add_argument("--reports", default=None, help="folder for the reports")
    train_parser.add_argument("--fast", action="store_true", help="skip the model comparison")
    train_parser.set_defaults(func=cmd_train)

    evaluate_parser = subparsers.add_parser("evaluate", help="score the saved model again")
    evaluate_parser.set_defaults(func=cmd_evaluate)

    predict_parser = subparsers.add_parser("predict", help="check one email file")
    predict_parser.add_argument("file", nargs="?", help=".eml or .txt file")
    predict_parser.add_argument("--text", help="check a string instead of a file")
    predict_parser.add_argument("--json", action="store_true", help="print JSON")
    predict_parser.set_defaults(func=cmd_predict)

    demo_parser = subparsers.add_parser("demo", help="check the sample emails")
    demo_parser.set_defaults(func=cmd_demo)

    info_parser = subparsers.add_parser("info", help="show dataset information")
    info_parser.add_argument("--data", default=str(config.DATA_FILE))
    info_parser.set_defaults(func=cmd_info)

    menu_parser = subparsers.add_parser("menu", help="open the menu")
    menu_parser.set_defaults(func=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(raw_args if raw_args else ["--help"] if not sys.stdin.isatty() else [])
    if getattr(args, "no_color", False):
        ui.use_colour(False)

    if not raw_args and sys.stdin.isatty():
        try:
            interactive(parser)
        finally:
            _pause()
        return 0

    if args.command == "menu":
        return interactive(parser)

    if not hasattr(args, "func") or args.func is None:
        parser.print_help()
        return 0

    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\nStopped.")
        return 130

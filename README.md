# PhishGuard - Phishing Email Detection Model

A machine learning model that reads an email and says if it is **Phishing** or **Safe**.
It is trained with **scikit-learn** on a dataset of real phishing and legitimate emails.

![PhishGuard training output](screenshots/train.png)

## What it does

- **Trains on a real dataset** of phishing and legitimate emails (5,280 emails, from public research corpora).
- **Learns from two things:** the words in the email, and the links and wording patterns a person can read.
- **Classifies every email** as Phishing or Safe, with a confidence score.
- **Shows accuracy and a confusion matrix**, plus precision, recall, F1 and ROC AUC.
- **Explains each verdict:** which link or phrase caused the score.

The model reaches **99.34% accuracy** on emails it has never seen.

## Results

Numbers from `python main.py train` (test set = 1,056 emails, never used in training):

| Metric | Value |
|---|---|
| Accuracy | 99.34% |
| Precision (phishing) | 99.60% |
| Recall (phishing) | 98.99% |
| F1 score (phishing) | 99.29% |
| ROC AUC | 0.9992 |

| | Predicted legitimate | Predicted phishing |
|---|---|---|
| **True legitimate** | 557 | 2 |
| **True phishing** | 5 | 492 |

![Confusion matrix](reports/confusion-matrix.svg)

Two models were compared with 3-fold cross-validation:

| Model | Accuracy | F1 |
|---|---|---|
| Logistic Regression | 98.84% | 98.76% |
| Linear SVM | 99.10% | 99.04% |

The stronger one (Linear SVM) was kept. Full details: [reports/model-report.md](reports/model-report.md).

## Quick start

1. Install the two libraries:

   ```
   pip install -r requirements.txt
   ```

2. Train the model (about one minute):

   ```
   python main.py train
   ```

3. Check the sample emails:

   ```
   python main.py demo
   ```

**Windows tip:** double-click `main.py`, or run `python main.py` with no arguments.
A menu opens and the window stays open until you press Enter.

![PhishGuard demo](screenshots/demo.png)

## Commands

| Command | What it does |
|---|---|
| `python main.py` | Open the menu |
| `python main.py menu` | Open the menu from any shell |
| `python main.py train` | Train the model and write the report |
| `python main.py evaluate` | Score the saved model again |
| `python main.py predict samples/phishing-login.eml` | Check one email file |
| `python main.py predict --text "..."` | Check a piece of text |
| `python main.py demo` | Check all sample emails |
| `python main.py info` | Show dataset information |

Add `--json` to `predict` for machine-readable output, and `--no-color` to turn off colours.

## How it works

```
email text
    |
    +--> signals       21 hand-written checks: links, IP links, urgent words,
    |                  password requests, money words, capital letters
    |
    +--> word TF-IDF   single words and word pairs
    |
    +--> char TF-IDF   letter patterns, 3 to 4 characters (helps with odd spelling)
    |
    v
linear classifier (Linear SVM with probability calibration)
    |
    v
Phishing / Safe + confidence + reasons
```

- HTML is turned into plain text first, and links are kept, so the model reads what a person reads.
- The model is saved to `models/phishing_model.joblib`. The next run loads it instead of training again.
- Every email score also lists the link or phrase that raised the score, so the result is easy to check.

## Project layout

```
phishing email detector/
├── main.py                  entry point
├── phishguard/
│   ├── cli.py               commands and menu
│   ├── config.py            paths and seed
│   ├── data.py              load, check, split the dataset
│   ├── features.py          signal checks and text clean-up
│   ├── model.py             train, evaluate, save, score
│   ├── readers.py           read .eml and .txt files
│   ├── report.py            Markdown, JSON and SVG reports
│   └── ui.py                colours and tables
├── data/emails.csv          the dataset
├── models/                  saved model (made by "train")
├── reports/                 model report, metrics, confusion matrix chart
├── samples/                 four example emails
├── screenshots/             pictures used in this README
├── scripts/build_dataset.py rebuilds the dataset
└── tests/                   43 tests
```

## Dataset

`data/emails.csv` has four columns: `subject, body, label, source`. `label` is `1` for phishing and `0` for legitimate.

| Source | Emails | Type |
|---|---|---|
| Enron | 1,198 | legitimate company mail |
| SpamAssassin | 800 | legitimate mail |
| Ling | 799 | legitimate mailing lists |
| Nazario | 1,389 | phishing |
| Nigerian fraud | 1,094 | phishing |

All five are public research corpora, used for teaching and research.
`scripts/build_dataset.py` shows the download links and rebuilds the file.
Bodies are cut to 1,500 characters to keep the file small.

**Use your own data:** any CSV with the same four columns works:

```
python main.py train --data path/to/your-emails.csv
```

## What I learned

- A model is only as good as its data. Legitimate emails in public corpora are mostly plain text,
  so an early version flagged HTML newsletters. I fixed it by turning HTML into text for both
  training and prediction, instead of trusting a "has HTML" flag.
- Accuracy alone hides mistakes. The confusion matrix showed exactly which five phishing emails
  were missed, and the recall number is what matters for security work.
- Explainable output is worth the extra code. A score with a reason ("link goes to a raw IP
  address") can be checked by a person; a bare percentage cannot.

## Limits

- The data comes from 1998-2010 era mail. Modern phishing can look different.
- The model reads text and links only. It does not check sender reputation, mail headers or attachments.
- About one in a hundred phishing emails still passes. Use the score as one signal, not as the only check.

## License

MIT. See [LICENSE](LICENSE).

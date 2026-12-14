# PhishGuard - model report

Generated on 14 Dec 2026, 21:29.

## Dataset

| Item | Value |
|---|---|
| Emails | 5280 |
| Phishing | 2483 |
| Legitimate | 2797 |
| Training rows | 4224 |
| Test rows | 1056 |
| Sources | enron (1198), ling (799), nazario (1389), nigerian (1094), spamassassin (800) |

The test rows are never used during training, so the numbers below are honest.

## Model chosen

**Linear SVM** was picked after 3-fold cross-validation on the training rows.

| Model | Accuracy | F1 (phishing) | Precision | Recall | Fit time |
|---|---|---|---|---|---|
| Logistic Regression | 98.84% | 98.76% | 98.89% | 98.64% | 5.0s |
| Linear SVM | 99.10% | 99.04% | 99.09% | 98.99% | 7.9s |

## Results on the test set

| Metric | Value |
|---|---|
| Accuracy | 99.34% |
| Precision (phishing) | 99.60% |
| Recall (phishing) | 98.99% |
| F1 score (phishing) | 99.29% |
| ROC AUC | 0.9992 |
| Specificity (legitimate) | 99.64% |
| Test rows | 1056 |

### Confusion matrix

| | Predicted legitimate | Predicted phishing |
|---|---|---|
| **True legitimate** | 557 | 2 |
| **True phishing** | 5 | 492 |

### Accuracy per source

| Source | Test rows | Accuracy |
|---|---|---|
| enron | 238 | 100.00% |
| ling | 150 | 100.00% |
| nazario | 287 | 98.61% |
| nigerian | 210 | 99.52% |
| spamassassin | 171 | 98.83% |

## Strongest signals

Checks that pull a verdict towards each class:

- **Towards phishing:** uppercase ratio, generic greeting, money hits, credential hits, urgency hits, url shortener
- **Towards legitimate:** url no https, url count, word count, dollar signs, digit ratio

## Missed emails (7)

|
 
S
u
b
j
e
c
t
 
|
 
T
r
u
e
 
l
a
b
e
l
 
|
 
M
o
d
e
l
 
s
a
i
d
 
|
 
S
o
u
r
c
e
 
|


|
-
-
-
|
-
-
-
|
-
-
-
|
-
-
-
|
| NYTimes.com Article: Texas Pacific Goes Where Others Fear to Spend | Legitimate | Phishing | spamassassin |
| HELLO, | Phishing | Legitimate | nigerian |
| Mail Update. | Phishing | Legitimate | nazario |
| santender@infoemail.com | Phishing | Legitimate | nazario |
| Sistema de Alarma SIN CARGO (en comodato) | Phishing | Legitimate | nazario |
| [NOVICE] pl/pgsql and returns timestamp type | Legitimate | Phishing | spamassassin |
| Wijzigingen in onze Servicevoorwaarden en het Privacybeleid | Phishing | Legitimate | nazario |

## How to read this

- **Precision** = of the emails marked phishing, how many were phishing.
- **Recall** = of the real phishing emails, how many were caught.
- A miss (false negative) is worse than a false alarm, so recall matters most.

## Limits

- The dataset comes from public research corpora (1998-2010 era). Modern phishing can look different.
- The model reads text and links only. It does not check sender reputation or real mail headers.
- Use the score as one signal, not as a final decision.

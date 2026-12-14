# PhishGuard - demo report

Model: Linear SVM

| Sample | Verdict | Phishing chance |
|---|---|---|
| phishing-login.eml | Phishing | 100.0% |
| phishing-prize.eml | Phishing | 100.0% |
| safe-meeting.eml | Legitimate | 6.9% |
| safe-newsletter.eml | Legitimate | 1.1% |

## phishing-login.eml

- Subject: Your account has been locked - action required within 24 hours
- Verdict: **Phishing** (100.0% confidence)
- 1 link(s) point to a raw IP address, not a domain name
- links use plain http, so the traffic is not encrypted
- 6 phrases ask for account details or a login
- 2 phrases push the reader to act fast
- the text threatens the reader with account loss or legal action
- the greeting is generic instead of using a name
- Model words: your, account, your account

## phishing-prize.eml

- Subject: CONGRATULATIONS! YOU HAVE WON $950,000.00 USD
- Verdict: **Phishing** (100.0% confidence)
- 1 shortened link(s) hide the real destination
- links use plain http, so the traffic is not encrypted
- 10 phrases about money, prizes or refunds
- the greeting is generic instead of using a name
- many exclamation marks
- Model words: your

## safe-meeting.eml

- Subject: Re: Sprint review moved to Thursday 3 pm
- Verdict: **Legitimate** (93.1% confidence)
- no common phishing signals found

## safe-newsletter.eml

- Subject: Python Weekly - Issue 681
- Verdict: **Legitimate** (98.9% confidence)
- no common phishing signals found

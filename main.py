#!/usr/bin/env python3
"""PhishGuard - start here.

Examples:
    python main.py                # menu
    python main.py train          # train the model
    python main.py predict samples/phishing-login.eml
    python main.py demo           # check the sample emails
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:  # keep Windows consoles from crashing on box characters
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass

from phishguard.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

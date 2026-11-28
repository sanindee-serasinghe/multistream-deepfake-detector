"""Put legacy/src on the path, matching `python legacy/src/<script>.py`."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "legacy" / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

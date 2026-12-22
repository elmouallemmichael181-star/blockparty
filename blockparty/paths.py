import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RUNS = Path(os.environ.get("BP_RUNS", ROOT / "runs"))

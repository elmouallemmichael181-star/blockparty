import os, shutil
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
SHIPPED = ROOT / "data"
HOME = os.environ.get("BP_HOME")              # set by GamePilot: learned state lives there and survives updates
DATA = Path(HOME) / "data" if HOME else SHIPPED
RUNS = Path(os.environ.get("BP_RUNS", Path(HOME) / "games" if HOME else ROOT / "runs"))
if HOME:                                      # start from the shipped knowledge, never overwrite what was learned
    for _f in SHIPPED.rglob("*"):
        _t = DATA / _f.relative_to(SHIPPED)
        if _f.is_file() and (not _t.exists() or _f.name == "digits.npz" and _f.read_bytes() != _t.read_bytes()):
            _t.parent.mkdir(parents=True, exist_ok=True)
            _tmp = _t.with_name(f"{_t.name}.{os.getpid()}"); shutil.copyfile(_f, _tmp); os.replace(_tmp, _t)

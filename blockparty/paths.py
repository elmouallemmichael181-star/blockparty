import json, os, shutil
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
    try:                                      # an update brings a better champion: use it, unless this Mac already trained its own
        _new, _own = (json.loads((_d / "champion.json").read_text()) for _d in (SHIPPED, DATA))
        if _own["current"] != _new["current"] and _own["current"] in {h["from"] for h in _new["history"]} | {h["to"] for h in _new["history"]}:
            _tmp = DATA / f"champion.{os.getpid()}"; shutil.copyfile(SHIPPED / "champion.json", _tmp); os.replace(_tmp, DATA / "champion.json")
            if (DATA / "trainer.npz").exists():
                os.replace(DATA / "trainer.npz", DATA / "trainer.previous.npz")      # training continues from the new champion
    except (OSError, ValueError, KeyError):
        pass

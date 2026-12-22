"""Shape catalogue. 'seen' = count in real gameplay footage; everything else is a prior.
The solver accepts shapes outside this list; the catalogue only drives simulation."""
import json
from .paths import DATA
from .rules import parse

_FAMILIES = {
    "mono": ["X"], "I2": ["XX", "X/X"], "I3": ["XXX", "X/X/X"], "I4": ["XXXX", "X/X/X/X"],
    "I5": ["XXXXX", "X/X/X/X/X"], "corner3": ["X./XX", ".X/XX", "XX/X.", "XX/.X"], "O4": ["XX/XX"],
    "L4": ["X./X./XX", ".X/.X/XX", "XX/X./X.", "XX/.X/.X", "XXX/X..", "XXX/..X", "X../XXX", "..X/XXX"],
    "T4": ["XXX/.X.", ".X./XXX", "X./XX/X.", ".X/XX/.X"], "S4": [".XX/XX.", "XX./.XX", "X./XX/.X", ".X/XX/X."],
    "L5": ["X../X../XXX", "..X/..X/XXX", "XXX/X../X..", "XXX/..X/..X"], "R6": ["XXX/XXX", "XX/XX/XX"],
    "O9": ["XXX/XXX/XXX"],
}
SHAPES = {f"{f}:{p}": parse(p) for f, ps in _FAMILIES.items() for p in ps}
NAMES, MASKS = list(SHAPES), list(SHAPES.values())
OBS_FILE = DATA / "piece_observations.json"


def observed():
    return json.loads(OBS_FILE.read_text())["counts"] if OBS_FILE.exists() else {}


def belief(prior=1.0):
    """Dirichlet posterior mean (up to scale): family-balanced prior + footage counts."""
    obs, out = observed(), []
    total = prior * len(MASKS)
    for name in NAMES:
        fam = name.split(":")[0]
        pat = name.split(":")[1]
        out.append(total / len(_FAMILIES) / len(_FAMILIES[fam]) + obs.get(pat, 0))
    return out

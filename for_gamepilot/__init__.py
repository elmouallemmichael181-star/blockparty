"""Block Party for GamePilot. The heavy part loads (and compiles its solver once) on first use, so a problem
here can never stop GamePilot or the other games from starting."""
import os

from ...config import data_dir
from ..base import GamePlugin, ParamSpec


class Plugin(GamePlugin):
    name = "block_party"
    description = "8x8 block puzzle: exhaustive tray search, learned board evaluation, retrains itself after your games."
    input_kind = "drag"
    rollback_metric = "score_per_min"
    _sim = False

    @property
    def core(self):
        os.environ.setdefault("BP_HOME", str(data_dir() / "block_party"))
        from .blockparty import gamepilot_plugin
        return gamepilot_plugin

    def param_specs(self, profile):
        return [ParamSpec("think_ms", 120, 20, 400, "Longest planning time per move", optimize=False)]

    def canonical_size(self, profile):
        w = int(profile.get("vision", {}).get("canonical_width", 360))
        return w, round(w * float(profile.get("viewport", {}).get("aspect", 2.1727)))

    def create_vision(self, profile, physics, ocr_backend=None):
        return self.core.Vision()

    def create_strategy(self, profile, params, physics, frame_size):
        sim, self._sim = self._sim, False                     # set by create_simulator when practice mode starts
        return self.core.Strategy(params, sim)

    def create_simulator(self, profile, physics, seed=0, randomize=True):
        self._sim = True
        return self.core.Simulator(seed, float(profile.get("simulator", {}).get("game_seconds", 300)))

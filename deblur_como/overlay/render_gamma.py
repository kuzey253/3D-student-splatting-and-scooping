"""render.py for models trained with TW_GAMMA=1 (train_tw.py): the scene holds linear radiance, so every render is
gamma-encoded (2.2) before it is scored or used by the test-pose optimization. Their render.py itself is run unchanged."""
import runpy
import sys

sys.path.insert(0, ".")
import gaussian_renderer

_render = gaussian_renderer.render


def render(*a, **k):
    pkg = _render(*a, **k)
    pkg["render"] = pkg["render"].clamp_min(1e-6) ** (1 / 2.2)
    return pkg


gaussian_renderer.render = render
runpy.run_path("render.py", run_name="__main__")

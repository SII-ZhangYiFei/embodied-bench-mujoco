import mujoco
import numpy as np

from .adult import SIZED


class Env:
    renderer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def render(self, camera="agentview", size=256, *, renderer="mujoco", samples=16):
        if renderer == "blender":
            from .blender import render_views

            frames, _ = render_views(
                self, {"view": camera}, size, size, samples=samples
            )
            return frames["view"]
        if renderer != "mujoco":
            raise ValueError(f"Unknown renderer {renderer}")
        if self.renderer is None or self.renderer.width != size:
            self.close_renderer()
            self.renderer = mujoco.Renderer(self.model, size, size)
        opt = mujoco.MjvOption()
        if getattr(self, "cloth", None) in ("sewn_strain", "sewn_panel", *SIZED):
            opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
        if self.hide_collision:
            opt.geomgroup[0] = 0
        self.renderer.update_scene(self.data, camera=camera, scene_option=opt)
        return self.renderer.render().copy()

    def close_renderer(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def close(self):
        self.close_renderer()

    def action(self, a):
        x = np.asarray(a, dtype=float)
        if x.shape != self.neutral.shape or not np.isfinite(x).all():
            raise ValueError(f"expected finite action of shape {self.neutral.shape}")
        return x.copy()

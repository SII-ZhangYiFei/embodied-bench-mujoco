"""Fail early if the selected MuJoCo GL context cannot render."""

import mujoco
from OpenGL import GL

model = mujoco.MjModel.from_xml_string("<mujoco/>")
with mujoco.Renderer(model, 32, 32) as renderer:
    renderer.update_scene(mujoco.MjData(model))
    renderer.render()
    print(mujoco.__version__, GL.glGetString(GL.GL_RENDERER).decode())

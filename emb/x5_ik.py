"""Radial inverse kinematics for X5A on the adult garment workbench."""

import numpy as np

from .adult import BASE_X, BASE_Y


def inverse(x, y, z, pitch, roll, jaw, side):
    """Elbow-up radial IK with neutral wrist swivel. Inputs mm and radians."""
    h = np.pi / 2 - pitch
    dx = side * (-x * 0.001 - BASE_X)
    dy = y * 0.001 - BASE_Y
    # X5 joint origins from the URDF. Resolve the lateral 0.5 mm offset
    # before projecting the elbow triangle onto the radial plane.
    r = np.sqrt(dx * dx + dy * dy - 0.0005**2)
    yaw = np.arctan2(-dx, dy) + np.arctan(0.0005 / r)
    height = z * 0.001 - 0.1005 + 0.25397 * np.sin(h)
    radius = r - 0.02 - 0.25397 * np.cos(h)
    a = 0.264
    b = np.hypot(0.245, 0.056)
    c = (height**2 + radius**2 - a * a - b * b) / (2 * a * b)
    if not abs(c) < 1:
        raise ValueError((x, y, z, pitch, c))
    angle = np.arccos(c)
    u = (
        np.pi
        - np.arctan2(height, radius)
        - np.arctan2(b * np.sin(angle), a + b * np.cos(angle))
    )
    v = np.pi - np.arctan2(0.056, 0.245) - angle
    return np.array([yaw, u, v, u - v - h, 0, -side * roll, jaw / 44])

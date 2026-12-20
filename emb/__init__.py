"""Small evaluation interface. Select the GL backend before importing MuJoCo."""

from pathlib import Path

CACHE = Path(__file__).resolve().parents[1] / ".cache"

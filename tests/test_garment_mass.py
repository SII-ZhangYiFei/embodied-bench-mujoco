import pytest

from physics.garment_mass import mass_config


def test_layout_mass():
    cfg = {
        "physics": {
            "mass": 0.05,
            "garment_config": {"particle_mass": 0.01},
            "particle_material": {"gravity_scale": 2},
        }
    }
    for earth in (False, True):
        out = mass_config(cfg, 9665, earth=earth)["physics"]
        assert out["garment_config"]["particle_mass"] * 9665 == pytest.approx(0.05)
        assert out["particle_material"]["gravity_scale"] == (1 if earth else 2)
    assert cfg["physics"]["garment_config"]["particle_mass"] == 0.01
    assert cfg["physics"]["particle_material"]["gravity_scale"] == 2
    for bad in (0, False, -2, 2.5):
        with pytest.raises(ValueError):
            mass_config(cfg, bad)

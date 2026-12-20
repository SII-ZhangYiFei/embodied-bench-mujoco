import json
from types import SimpleNamespace

import pytest

from emb import catalog, native_tasks


def test_native_partitions_are_separate():
    assert {"dmc", "gym", "mamujoco", "metaworld", "robosuite"} <= set(catalog.FAMILIES)
    assert set(native_tasks.gym_tasks.FAMILIES).isdisjoint(catalog.FAMILIES)
    assert set(catalog.FAMILIES) & set(native_tasks.SUITES) == set(
        native_tasks.SUITES
    ) - set(native_tasks.gym_tasks.FAMILIES)


def test_search_handles_banners_and_missing_packages(monkeypatch, capsys):
    def fake(cmd, **opts):
        if cmd[-1] == "libero":
            return SimpleNamespace(
                returncode=0, stdout="loading library\nlibero_goal 6 Put cheese away\n"
            )
        return SimpleNamespace(
            returncode=1, stderr="failure\nMissing optional package\n"
        )

    monkeypatch.setattr(catalog.subprocess, "run", fake)
    monkeypatch.setattr(
        "sys.argv",
        ["emb.catalog", "CHEESE", "--json", "--family", "libero", "dmc", "--strict"],
    )
    with pytest.raises(SystemExit) as error:
        catalog.main()
    assert error.value.code == 1
    data = json.loads(capsys.readouterr().out)
    assert data["unavailable"] == {"dmc": "Missing optional package"}
    assert data["counts"] == {"libero": 1}
    assert data["matches"][0]["command"] == "./run emb libero_goal 6"


def test_no_false_duplicate_counts(monkeypatch):
    def run(*args, **kwargs):
        return SimpleNamespace(returncode=0, stdout="dmc cartpole-swingup\n" * 2)

    monkeypatch.setattr(catalog.subprocess, "run", run)
    with pytest.raises(ValueError, match="Duplicate"):
        catalog.records("dmc")

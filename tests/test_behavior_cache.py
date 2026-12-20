import pytest

from emb import behavior


def test_behavior_first_run_and_conflicting_cache(tmp_path, monkeypatch):
    root = tmp_path / ".cache" / "behavior-source"
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    monkeypatch.setattr(behavior, "ROOT", root)
    behavior.link_source(a)
    behavior.link_source(a)
    assert root.samefile(a)
    with pytest.raises(ValueError):
        behavior.link_source(b)
    a.rmdir()
    with pytest.raises(ValueError):
        behavior.link_source(b)
    assert root.is_symlink() and root.readlink() == a.resolve()

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


import pytest


@pytest.fixture(autouse=True)
def _stand_noise_in_tmp(tmp_path, monkeypatch):
    """Engines under test keep their stand noise file (interaction.stand_noise_file,
    relative to the repo) in the test's own folder, never in the repo's run/."""
    import neurocinema.engine
    monkeypatch.setattr(neurocinema.engine, "repo_path", lambda name: tmp_path / name)

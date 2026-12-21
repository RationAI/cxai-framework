"""Generate archived web experiments in memory, outside the published demo."""

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def archived_explorer():
    import torch

    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        from build_explorer import annotate, build_data, render

        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            with torch.random.fork_rng(devices=[]):
                return render(annotate(build_data()))
        finally:
            torch.set_num_threads(threads)

from pathlib import Path

import pytest

DATA = Path(__file__).parents[1] / "data"


@pytest.mark.skipif(not (DATA / "test" / "ids.txt").exists(), reason="chưa chạy split_dataset.py")
def test_dev_test_disjoint_and_test_size():
    dev = set((DATA / "dev" / "ids.txt").read_text().split())
    test = set((DATA / "test" / "ids.txt").read_text().split())
    assert not dev & test
    assert len([i for i in test if i.startswith("synth_")]) == 60

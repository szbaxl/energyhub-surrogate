from argparse import Namespace
import json
from energyhub.demo import run


def test_full_pipeline(tmp_path):
    report = run(Namespace(output=str(tmp_path), train=8, horizon=3, epochs=2,
                           pretrain_epochs=2, ensemble=2, seed=9))
    assert report["test"]["repaired_balance_max_mw"] < 1e-6
    assert report["stress"]["repaired_bound_max_mw"] < 1e-6
    assert (tmp_path / "member_0.pt").exists()
    assert json.loads((tmp_path / "metrics.json").read_text())["dataset_sha256"]

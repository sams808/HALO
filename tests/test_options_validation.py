"""WorkflowOptions.from_dict rejects values of the wrong kind or range, and still accepts every valid form."""
from __future__ import annotations

import pytest

from halosaxs.core import pipeline as pl
from halosaxs.core.fit_workflow import WorkflowOptions


def test_defaults_and_valid_overrides_parse_unchanged():
    assert WorkflowOptions().problems() == []
    assert WorkflowOptions.from_dict(None).to_dict() == WorkflowOptions().to_dict()
    assert WorkflowOptions.from_dict(WorkflowOptions().to_dict()).to_dict() == WorkflowOptions().to_dict()   # round trip
    o = WorkflowOptions.from_dict({
        "dbic_min": 10, "floor": 0, "grain_p_bounds": [3.5, 4.5], "families": ["teubner_strey", "sphere"],
        "highq": ["flat"], "gate": "none", "unreferenced": "skip", "gate_null_max": 1.5, "nosmear_qmin": None,
        "second_population": False, "prescreen": 3,
        "offset_variant": {"factor": 1.06, "q_lo": 0.02, "q_hi": 0.035, "tag": "holder", "value": "H1"}})
    assert o.dbic_min == 10 and o.grain_p_bounds == (3.5, 4.5) and o.families == ("teubner_strey", "sphere")
    assert o.offset_variant["factor"] == 1.06 and o.gate_null_max == 1.5


@pytest.mark.parametrize("bad, word", [
    ({"floor": "abc"}, "floor"),
    ({"floor": -0.01}, "floor"),
    ({"floor": float("nan")}, "floor"),
    ({"dbic_min": 0}, "dbic_min"),
    ({"smear": "yes"}, "smear"),
    ({"smear": 1}, "smear"),
    ({"n_nodes": 12.0}, "n_nodes"),
    ({"n_nodes": 1}, "n_nodes"),
    ({"prescreen": True}, "prescreen"),
    ({"grain_p_bounds": [4.7, 3.7]}, "grain_p_bounds"),
    ({"grain_p_bounds": [3.7]}, "grain_p_bounds"),
    ({"oz_xi_bounds": ["1", "5"]}, "oz_xi_bounds"),
    ({"gate_window": [0.1, 0.1]}, "gate_window"),
    ({"gate": "maybe"}, "gate"),
    ({"unreferenced": "ignore"}, "unreferenced"),
    ({"highq": []}, "highq"),
    ({"highq": ["flat", "porod"]}, "highq"),
    ({"gate_null_max": "auto"}, "gate_null_max"),
    ({"offset_variant": 1.06}, "offset_variant"),
])
def test_wrong_kind_or_range_is_rejected_with_the_option_named(bad, word):
    with pytest.raises(ValueError, match=word):
        WorkflowOptions.from_dict(bad)


def test_several_problems_are_reported_together():
    with pytest.raises(ValueError) as exc:
        WorkflowOptions.from_dict({"floor": "abc", "gate": "maybe"})
    assert "floor" in str(exc.value) and "gate" in str(exc.value)


def test_unknown_keys_and_families_keep_their_own_errors():
    with pytest.raises(KeyError):
        WorkflowOptions.from_dict({"flor": 0.03})
    with pytest.raises(KeyError):
        WorkflowOptions.from_dict({"families": ["cubes"]})


def test_public_sample_key():
    cfg = pl.ProjectConfig(sample_key_regex=r"^(.*)_merged$")
    assert pl.sample_key(cfg, "abc_merged") == "abc" and pl.sample_key(cfg, "plain") == "plain"

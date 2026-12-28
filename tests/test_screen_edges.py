"""Synthetic repeat identities at the screening boundary."""

import pytest
from test_review_screen import query, sample, train

from polymermcp import screen
from polymermcp.domain import Problem


def test_diene_split_preserves_geometry_across_explicit_hydrogens():
    rows = [sample(i) for i in range(5)]
    # Replacing each inner directed H by the chain reverses its direction.
    rows[0]["repeat_smiles"] = r"*C/C=C\C=C\O*"  # ZE
    rows[4]["repeat_smiles"] = "*C/C=C(/[H])C(/[H])=C/O*"  # also ZE
    rows[1]["repeat_smiles"] = "*C/C=C/C=C/O*"  # EE

    # Four independent components, one per fold. Only the ZE pair belongs together.
    folds = train(rows).report["splits"].values()
    assert [set(ids) for ids in folds if len(ids) > 1] == [{"r00", "r04"}]


def test_discarded_stereo_marker_is_not_a_supported_repeat():
    rows = [sample(i) for i in range(40)]
    model = train(rows)
    rows[3]["repeat_smiles"] = "*N/CCCC*"  # no double bond for this direction
    assert screen.predict(model, [query(rows[3])]) == [
        {"material_id": "m3", "status": "abstain", "reason": "invalid_descriptor"}
    ]
    with pytest.raises(Problem) as exc:
        train(rows)
    assert exc.value.detail["code"] == "unsupported_repeat"

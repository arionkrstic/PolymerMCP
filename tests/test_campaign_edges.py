"""Synthetic checks at the public design boundaries."""

import numpy as np
import pytest

from polymermcp.design import Campaign, information
from polymermcp.domain import Problem


@pytest.mark.parametrize("source", ["rows", "grid"])
@pytest.mark.parametrize("bad", [np.bool_(True), np.array(True), np.complex128(0.01 + 1j)])
def test_nonreal_uncertainty_cannot_be_used_as_weight(source, bad):
    rows = [{"run_id": "a", "group": "a", "f0": 0.25, "X": 0.2, "F": 0.25, "dF": 0.01}]
    grid = [{"f0": 0.75, "X": 0.2, "dF": 0.01}]
    point = rows[0] if source == "rows" else grid[0]
    point["dF"] = bad
    with pytest.raises(Problem) as exc:
        information(rows, 1, 1, grid)
    assert exc.value.detail["code"] == "invalid_input"
    assert exc.value.detail["fields"] == [f"{source}.0.dF"]
    point["dF"] = np.float32(0.01)
    assert information(rows, 1, 1, grid)[0]["rank_after"] == 2


def _campaign():
    return Campaign(
        "synthetic",
        [{"id": str(i), "values": {"1": i}, "cost": 1} for i in range(2)],
        parameters={"1": {"lower": 0, "upper": 1, "decimals": 0, "unit": "fraction"}},
        objective="response",
        direction="maximize",
        unit="score",
        cost_unit="credits",
        seed=1,
    )


@pytest.mark.parametrize("field", ["values", "units"])
def test_reserve_rejects_changed_parameter_key(field):
    campaign = _campaign()
    offer = campaign.ask()
    changed = offer | {field: {1: offer[field]["1"]}}
    with pytest.raises(Problem) as exc:
        campaign.reserve(changed)
    assert exc.value.detail["code"] == "invalid_input"
    assert campaign.snapshot()["pending"] == []
    assert campaign.reserve(offer) == 1


@pytest.mark.parametrize("bad", [np.bool_(False), np.array(True), np.complex128(1 + 2j)])
def test_nonreal_result_leaves_reservation_and_review_current(bad):
    campaign = _campaign()
    first = campaign.ask()
    version = campaign.reserve(first)
    second = campaign.ask()
    assert first["candidate_id"] != second["candidate_id"]
    before = campaign.snapshot()
    args = {"unit": "score", "reviewer": "r", "version": version}
    with pytest.raises(Problem) as exc:
        campaign.tell(first["candidate_id"], bad, **args)
    assert exc.value.detail["code"] == "invalid_input"
    assert campaign.snapshot() == before
    assert campaign.ask() == second
    assert campaign.tell(first["candidate_id"], np.float32(0.5), **args) == version + 1
    with pytest.raises(Problem) as exc:
        campaign.reserve(second)
    assert exc.value.detail["code"] == "stale"

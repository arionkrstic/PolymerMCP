import pytest

from polymermcp.domain import Problem
from polymermcp.ingestion import COLUMNS, parse_csv


@pytest.mark.parametrize("profile", COLUMNS)
def test_template_round_trip(profile):
    from polymermcp.templates import template

    text = template(profile)
    assert text.startswith(COLUMNS[profile] + "\n")
    table = parse_csv(text.encode("utf-8"), profile)
    assert table["format"] == profile
    (row,) = table["rows"]
    for field in ("run_id", "group", "sample_id", "candidate_id"):
        if field in row:
            assert row[field].startswith("synthetic_")
    if profile == "iupac_v1":
        assert table["pair"] == {"m1_id": "A", "m2_id": "B"}


@pytest.mark.parametrize("profile", ["", "unknown", "IUPAC_V1"])
def test_invalid_profile(profile):
    from polymermcp.templates import template

    with pytest.raises(Problem) as exc:
        template(profile)
    assert exc.value.detail["code"] == "validation"

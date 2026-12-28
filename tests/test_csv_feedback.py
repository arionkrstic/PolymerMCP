import pytest

from polymermcp.domain import Problem
from polymermcp.ingestion import COLUMNS, parse_csv


def rejected(profile, csv):
    with pytest.raises(Problem) as exc:
        parse_csv(csv.encode("utf-8-sig"), profile)
    detail = exc.value.detail
    assert detail["code"] == "validation"
    assert detail["retryable"] is False
    assert "synthetic_marker" not in str(detail)
    return detail


@pytest.mark.parametrize("profile", COLUMNS)
@pytest.mark.parametrize("delimiter", [";", "\t"])
def test_wrong_delimiter_suggests_commas_without_accepting_it(profile, delimiter):
    error = rejected(profile, COLUMNS[profile].replace(",", delimiter))
    assert "comma" in error["message"].lower()
    assert COLUMNS[profile] in error["message"]
    assert error["fields"][0].startswith("1:")


def test_typo_locates_column_and_gives_exact_missing_spelling():
    header = COLUMNS["sec_v1"].replace("Mw", "mw")
    message = rejected("sec_v1", header)["message"]
    assert "column 3" in message and "Mw" in message


def test_extra_comma_shows_counts_and_decimal_separator():
    raw = COLUMNS["sec_v1"] + "\np,10,5,20,kDa,SEC,absolute,none"
    (issue,) = rejected("sec_v1", raw)["fields"]
    assert issue.startswith("2: Expected 7 columns, found 8")
    assert "decimal" in issue and "period" in issue


def test_extra_header_identified_by_position_only():
    error = rejected("dsc_v1", COLUMNS["dsc_v1"] + ",synthetic_marker")
    assert "column 8" in error["message"]


def test_duplicate_with_missing_header_does_not_guess_which_value_to_keep():
    header = COLUMNS["iupac_v1"].replace(",X,", ",F,")
    error = rejected("iupac_v1", header)
    assert "F" in error["message"] and "columns 7 and 8" in error["message"]
    assert "X" in error["message"]
    assert error["fields"] == ["1: Duplicate or missing headers"]


def test_duplicate_optional_header():
    header = COLUMNS["campaign_v1"] + ",detection_limit,detection_limit"
    message = rejected("campaign_v1", header)["message"]
    assert "detection_limit" in message and "columns 9 and 10" in message


@pytest.mark.parametrize(
    "profile,row,field,expected",
    [
        ("sec_v1", "p,synthetic_marker,20,kDa,SEC,absolute,none", "Mn", "finite number"),
        ("sec_v1", "p,10,inf,kDa,SEC,absolute,none", "Mw", "finite number"),
        ("dsc_v1", "p,nan,K,1,10,onset,air", "Tg", "finite number"),
        ("dsc_v1", "p,0,K,1,10,onset,air", "Tg", "above 0 K"),
        ("dsc_v1", "p,300,K,1,-1,onset,air", "rate", "positive"),
        ("dsc_v1", "p,300,K,1,synthetic_marker,onset,air", "rate", "finite number"),
        ("dsc_v1", "p,300,K,synthetic_marker,10,onset,air", "cycle", "positive integer"),
        ("dsc_v1", "p,300,K,0,10,onset,air", "cycle", "positive integer"),
        ("campaign_v1", "c,r,synthetic_marker,g,x,,K,", "status", "completed"),
    ],
)
def test_invalid_cell_names_field_and_expected_input(profile, row, field, expected):
    error = rejected(profile, f"{COLUMNS[profile]}\r\n\r\n{row}")
    (issue,) = error["fields"]
    assert issue.startswith(f"3: {field}:") and expected in issue

import pytest

from polymermcp.domain import Problem
from polymermcp.ingestion import COLUMNS, parse_csv


@pytest.mark.parametrize(
    "profile,column,row",
    [
        ("iupac_v1", "units", "r,g,A,B,c,.5,.2,.4,,%"),
        ("iupac_v1", " F", "r,g,A,B,c,.5,.2,.4,,.8"),
        ("sec_v1", "Mw_units", "p,10,20,kg/mol,sec,absolute,none,g/mol"),
        ("sec_v1", "dispersity", "p,10,20,kg/mol,sec,absolute,none,3"),
        ("dsc_v1", "rate_units", "p,25,degC,2,10,onset,air,K/s"),
        ("campaign_v1", "unit", "c,r,completed,g,x,25,K,,degC"),
    ],
)
def test_ambiguous_header(profile, column, row):
    raw = f"{COLUMNS[profile]},{column}\n{row}".encode()
    with pytest.raises(Problem) as exc:
        parse_csv(raw, profile)
    assert exc.value.detail["fields"] == [f"1: Unexpected column {column!r} for {profile}"]


def test_duplicate_header_reports_line_one():
    raw = f"{COLUMNS['iupac_v1']},F\nr,g,A,B,c,.5,.2,.4,,.7"
    with pytest.raises(Problem) as exc:
        parse_csv(raw.encode(), "iupac_v1")
    assert exc.value.detail["fields"] == ["1: Duplicate or missing headers"]


def test_observation_errors_identify_fields_and_record_starts():
    raw = (
        "run_id,group,m1_id,m2_id,conditions,f0,X,F,dF\r\n"
        "r,g,A,B,c,.5,.2,.4,\r\n"
        "\r\n"
        "a,g,A,B,c,-.1,.2,.4,\r\n"
        "b,g,A,B,c,.5,1,.4,\r\n"
        "d,g,A,B,c,.5,.2,1.1,\r\n"
        "e,g,A,B,c,.5,.2,.4,0\r\n"
        'f,g,A,B,"hot\r\nroom",.5,.2,.4,\r\n'
        "h,g,B,A,c,.5,.2,.4,\r\n"
        "r,g,A,B,c,.6,.2,.4,\r\n"
        "i,g,A,B,c,.5,0,.4,\r\n"
        "j,g,A,B,c,.1,.5,.9,\r\n"
    ).encode("utf-8-sig")
    with pytest.raises(Problem) as exc:
        parse_csv(raw, "iupac_v1")
    assert exc.value.detail["fields"] == [
        "4: f0: Input should be greater than or equal to 0",
        "5: X: Input should be less than 1",
        "6: F: Input should be less than or equal to 1",
        "7: dF: Input should be greater than 0",
        "8: Ordered monomers or conditions differ from first run",
        "10: Ordered monomers or conditions differ from first run",
        "11: Group or initial feed changed within a run",
        "12: X: Input should be greater than 0",
        "13: Value error, Cumulative composition consumes more than the available feed",
    ]


def test_out_of_range_fractions_cannot_round_to_valid_endpoints():
    raw = (
        "run_id,group,m1_id,m2_id,conditions,f0,X,F,dF\n"
        "a,g,A,B,c,1.00000000000000001,.2,1,\n"
        "b,g,A,B,c,.5,.2,-1e-500,\n"
    )
    with pytest.raises(Problem) as exc:
        parse_csv(raw.encode(), "iupac_v1")
    assert exc.value.detail["fields"] == [
        "2: f0: Expected a fraction between 0 and 1",
        "3: F: Expected a fraction between 0 and 1",
    ]


def test_malformed_record_after_blank_line_retains_earlier_errors():
    raw = (
        "run_id,group,m1_id,m2_id,conditions,f0,X,F,dF\n"
        "r,g,A,B,c,.5,20%,.4,\n"
        "s,g,A,B,c,.5,.2,nan,\n"
        "t,g,A,B,c,.5,.2,.4,inf\n"
        "\n"
        'u,g,A,B,"hot\nroom,.5,.2,.4,'
    )
    with pytest.raises(Problem) as exc:
        parse_csv(raw.encode(), "iupac_v1")
    assert exc.value.detail["fields"] == [
        "2: X: Expected a finite number",
        "3: F: Expected a finite number",
        "4: dF: Expected a finite number",
        "6: unexpected end of data",
    ]


@pytest.mark.parametrize(
    "profile,row,message",
    [
        (
            "sec_v1",
            "p,10,20,mg/mol,sec,absolute,none",
            "Use g/mol, kg/mol, Da or kDa and conventional or absolute calibration",
        ),
        ("dsc_v1", "p,25,degF,2,10,onset,air", "Use K or degC and midpoint or onset"),
    ],
)
def test_unknown_units(profile, row, message):
    with pytest.raises(Problem) as exc:
        parse_csv(f"{COLUMNS[profile]}\n\n{row}".encode(), profile)
    assert exc.value.detail["fields"] == [f"3: {message}"]


def test_explicit_units_are_normalized_per_row():
    sec = (
        b"sample_id,Mn,Mw,units,method,calibration,standard\n"
        b"p,10,20,kDa,SEC,absolute,none\nq,10000,20000,Da,SEC,absolute,none"
    )
    for row in parse_csv(sec, "sec_v1")["rows"]:
        assert (row["Mn"], row["Mw"], row["units"]) == (10000, 20000, "g/mol")
    dsc = (
        "sample_id,Tg,units,cycle,rate,criterion,history\n"
        "p,25,°C,1,10,onset,air\nq,298.15,K,1,10,onset,air"
    )
    for row in parse_csv(dsc.encode(), "dsc_v1")["rows"]:
        assert row["Tg"] == pytest.approx(298.15)
        assert row["units"] == "K"


def test_valid_reordered_columns_and_optional_campaign_limit():
    raw = b"group,run_id,m1_id,m2_id,conditions,X,f0,F,dF\ng,a,A,B,c,.2,0,0,\ng,b,A,B,c,.2,1,1,"
    rows = parse_csv(raw, "iupac_v1")["rows"]
    assert [row["F"] for row in rows] == [0, 1]
    campaign = (
        b"candidate_id,run_id,status,group,factors,responses,units,reason,detection_limit\n"
        b"c,r,censored,g,x,,K,,0.2"
    )
    assert parse_csv(campaign, "campaign_v1")["rows"][0]["detection_limit"] == "0.2"

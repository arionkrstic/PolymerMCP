import csv
import io
from pathlib import Path

import pytest

from polymermcp.domain import Problem

RAW = Path("examples/synthetic.csv").read_bytes()


def parse(raw, fmt="iupac_v1", **kwargs):
    from polymermcp.ingestion import parse_csv

    return parse_csv(raw, fmt, **kwargs)


def test_aliquots():
    data = parse(RAW, standard=True)
    assert len(data["rows"]) == 15
    assert data["pair"] == {"m1_id": "A", "m2_id": "B"}
    assert data["standard"] is True
    assert not parse(RAW)["standard"]
    assert parse(RAW.replace(b"\n", b"\r\n"))["rows"] == data["rows"]


def test_rows_rejected_together():
    rows = list(csv.reader(io.StringIO(RAW.decode())))
    rows[2][3] = "C"
    rows[3][4] = "hot"
    rows[4][-1] = "nan"
    rows[6][-2] = "1.5"
    rows[8][1] = "another"
    with pytest.raises(Problem) as e:
        parse(("\n".join(",".join(row) for row in rows)).encode())
    assert {int(v.split(":")[0]) for v in e.value.detail["fields"]} >= {3, 4, 5, 7, 9}


def test_sec():
    raw = b"sample_id,Mn,Mw,units,method,calibration,standard\nP,13,26,kg/mol,SEC,conventional,PS"
    row = parse(raw, "sec_v1")["rows"][0]
    assert row["Mn"] == 13000 and row["dispersity"] == 2
    with pytest.raises(Problem):
        parse(raw.replace(b"26", b"10"), "sec_v1")


def test_dsc():
    raw = b"sample_id,Tg,units,cycle,rate,criterion,history\nP,25,degC,2,10,midpoint,quenched"
    assert parse(raw, "dsc_v1")["rows"][0]["Tg"] == pytest.approx(298.15)
    with pytest.raises(Problem):
        parse(raw.replace(b"midpoint", b""), "dsc_v1")


def test_campaign():
    raw = b"candidate_id,run_id,status,group,factors,responses,units,reason\nA,a,failed,g,l=5,,K,spill"
    assert parse(raw, "campaign_v1")["rows"][0]["reason"] == "spill"
    with pytest.raises(Problem):
        parse(raw.replace(b"spill", b""), "campaign_v1")


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        RAW.replace(b"run_id", b"group"),
        RAW + b"a,b",
        RAW.replace(b",0.01", b",-1"),
        RAW.replace(b",A,B,", b",A,A,"),
        RAW.replace(b"g1", b"../g"),
    ],
)
def test_bad_inputs(raw):
    with pytest.raises(Problem):
        parse(raw)

from copy import deepcopy

import pytest

from polymermcp.coverage import table_summary
from polymermcp.ingestion import COLUMNS, parse_csv


def test_iupac_counts_aliquots_runs_and_groups_separately():
    data = parse_csv(
        b"run_id,group,m1_id,m2_id,conditions,f0,X,F,dF\n"
        b"r1,g1,B,A,cold,0.4,0.5,0.4,0.01\n"
        b"r1,g1,B,A,cold,0.4,0.1,0.4,\n"
        b"r2,g1,B,A,cold,0.8,0.8,0.8,0.02\n"
        b"r3,g2,B,A,cold,0.2,0.3,0.2,\n",
        "iupac_v1",
        standard=True,
    )
    original = deepcopy(data)
    assert table_summary(data) == {
        "format": "iupac_v1",
        "rows": 4,
        "pair": {"m1_id": "B", "m2_id": "A"},
        "conditions": "cold",
        "groups": 2,
        "runs": 3,
        "f0_range": [0.2, 0.8],
        "X_range": [0.1, 0.8],
        "standard": True,
        "missing_dF": 2,
        "eligible_inverse_variance": False,
    }
    assert data == original


@pytest.mark.parametrize("standard", [False, True])
def test_complete_uncertainties_require_standard_declaration(standard):
    raw = f"{COLUMNS['iupac_v1']}\nr,g,A,B,warm,0.4,0.2,0.4,0.01\n"
    summary = table_summary(parse_csv(raw.encode(), "iupac_v1", standard=standard))
    assert summary["missing_dF"] == 0
    assert summary["standard"] is standard
    assert summary["eligible_inverse_variance"] is standard
    assert summary["X_range"] == [0.2, 0.2]


def test_iupac_long_conditions_are_explicitly_abbreviated():
    raw = f"{COLUMNS['iupac_v1']}\nr,g,A,B,{'a' * 10000},0.4,0.2,0.4,\n"
    summary = table_summary(parse_csv(raw.encode(), "iupac_v1"))
    assert len(summary["conditions"]) <= 256
    assert summary["conditions_truncated"] is True


def test_sec_counts_distinct_samples_and_methods_without_pooling():
    raw = (
        b"sample_id,Mn,Mw,units,method,calibration,standard\n"
        b"s1,10,15,kDa,SEC,conventional,PS\n"
        b"s1,12,16,kDa,MALS,absolute,none\n"
        b"s2,20,25,kDa,SEC,conventional,PS\n"
    )
    assert table_summary(parse_csv(raw, "sec_v1")) == {
        "format": "sec_v1",
        "rows": 3,
        "samples": 2,
        "methods": 2,
    }


def test_dsc_counts_distinct_samples_and_criteria_without_pooling():
    raw = (
        b"sample_id,Tg,units,cycle,rate,criterion,history\n"
        b"s1,300,K,1,10,onset,cooled\n"
        b"s1,305,K,1,10,midpoint,cooled\n"
        b"s1,306,K,2,10,midpoint,cooled\n"
    )
    assert table_summary(parse_csv(raw, "dsc_v1")) == {
        "format": "dsc_v1",
        "rows": 3,
        "samples": 1,
        "criteria": 2,
    }


def test_campaign_counts_statuses_without_returning_responses_or_reasons():
    raw = (
        b"candidate_id,run_id,status,group,factors,responses,units,reason,detection_limit\n"
        b"a,r1,completed,g,x,10,K,,\n"
        b"b,r2,failed,g,x,,K,interrupted,\n"
        b"c,r3,censored,g,x,,K,,5\n"
        b"d,r4,pending,g,x,,K,,\n"
        b"e,r5,completed,g,x,20,K,,\n"
    )
    assert table_summary(parse_csv(raw, "campaign_v1")) == {
        "format": "campaign_v1",
        "rows": 5,
        "status_counts": {"completed": 2, "failed": 1, "censored": 1, "pending": 1},
    }

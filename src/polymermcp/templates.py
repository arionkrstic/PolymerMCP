"""Minimal synthetic CSV examples for ingestion."""

from .domain import Problem
from .ingestion import COLUMNS

_EXAMPLES = {
    "iupac_v1": "synthetic_run1,synthetic_group1,A,B,standard,0.1,0.1,0.17494221876386,0.01",
    "sec_v1": "synthetic_sample1,13,26,kg/mol,SEC,conventional,PS",
    "dsc_v1": "synthetic_sample1,25,degC,2,10,midpoint,quenched",
    "campaign_v1": (
        "synthetic_candidate1,synthetic_run1,completed,synthetic_group1,f0=0.5,Tg=298,K,"
    ),
}


def template(profile: str) -> str:
    """Return a CSV header and one synthetic row as UTF-8 encodable text."""
    if profile not in COLUMNS:
        raise Problem("validation", "Choose a supported profile: " + ", ".join(COLUMNS))
    return f"{COLUMNS[profile]}\n{_EXAMPLES[profile]}\n"

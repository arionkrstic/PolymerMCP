"""Audit reported precision, not accuracy. No network requests or data redistribution."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from xml.etree import ElementTree

from polymermcp.balance import check_balance

DOI = "10.1039/d6sc02232d"


def audit(xml: bytes) -> dict:
    if len(xml) > 4_000_000 or b"<!ENTITY" in xml.upper() or b"\x00" in xml:
        raise ValueError("Expected a small UTF-8 JATS article without entity declarations")
    root = ElementTree.fromstring(xml.decode("utf-8"))
    table = root.find(".//table-wrap[@id='tab1']")
    if table is None or root.findtext(".//article-id[@pub-id-type='doi']", "").lower() != DOI:
        raise ValueError("Expected Alexander et al., Table 1, DOI " + DOI)
    headers = ["".join("".join(h.itertext()).split()) for h in table.findall(".//thead/tr/th")]
    foot = ""
    notes = table.find(".//table-wrap-foot")
    if notes is not None:
        foot = "".join("".join(notes.itertext()).split())
    if (
        headers != ["Variant", "AIBNawt%", "f10,givenb", "f10,experimentalc", "f1d", "Xef", "F1g"]
        or "f10,givenvalues" not in foot
    ):
        raise ValueError("Table layout or composition basis changed; check notes before analysis")
    rows = table.findall(".//tbody/tr")
    if len(rows) != 20:
        raise ValueError("Expected 20 variants")
    flags: dict[str, list[int]] = {"recipe": [], "initial_nmr": []}
    for variant, row in enumerate(rows, 1):
        cells = ["".join(cell.itertext()).strip() for cell in row]
        if (
            len(cells) != 7
            or cells[0] != str(variant)
            or not all(re.fullmatch(r"[01]\.\d{2}", cell) for cell in cells[2:])
        ):
            raise ValueError(f"Check order and decimal precision of variant {variant}")
        recipe, nmr, feed, x, composition = map(float, cells[2:])
        for basis, initial in (("recipe", recipe), ("initial_nmr", nmr)):
            if not check_balance(initial, x, feed, composition, 0.005)["compatible"]:
                flags[basis].append(variant)
    return {
        "doi": DOI,
        "xml_sha256": hashlib.sha256(xml).hexdigest(),
        "variants": len(rows),
        "outside_rounding_by_initial_basis": flags,
        "interpretation": "Derived composition uses recipe feed. No independent validation.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("article", type=Path, help="Local Europe PMC JATS XML for PMC13103962")
    with parser.parse_args().article.open("rb") as stream:
        print(json.dumps(audit(stream.read(4_000_001)), indent=2))

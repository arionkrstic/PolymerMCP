"""Exercise the public command line without implicitly opening a project."""

import json
import sys

from polymermcp.cli import main
from polymermcp.store import Project
from polymermcp.templates import template


def test_templates(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["polymermcp", "template", "dsc_v1"])
    assert main() == 0
    assert capsys.readouterr().out == template("dsc_v1")
    sys.argv.extend(["--json"])
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["csv"] == template("dsc_v1")
    assert not list(tmp_path.iterdir())
    dest = tmp_path / "new data.csv"
    sys.argv.extend(["--out", str(dest)])
    assert main() == 0
    assert dest.read_bytes() == template("dsc_v1").encode()
    dest.write_bytes(b"preserve")
    assert main() != 0
    assert dest.read_bytes() == b"preserve"


def test_audit(monkeypatch, capsys, tmp_path):
    root = tmp_path / "experiment"
    monkeypatch.setattr(sys, "argv", ["polymermcp", "audit", "--project", str(root), "--json"])
    assert main() != 0
    assert not root.exists()
    capsys.readouterr()
    Project(root, create=True)
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_screen(monkeypatch, capsys, tmp_path):
    from test_screening import synthetic

    rows = synthetic(48)
    train = tmp_path / "training.json"
    query = tmp_path / "queries.json"
    candidate = {
        k: v
        for k, v in rows[19].items()
        if k in {"material_id", "conditions_id", "repeat_smiles", "mn_g_mol", "dispersity"}
    }
    candidate["material_id"] = "candidate"
    train.write_text(json.dumps(rows), encoding="utf-8")
    query.write_text(json.dumps([candidate]), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["polymermcp", "screen", str(train), str(query), "--json"])
    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["source_evidence"] == "simulated" and result["evidence"] == "predicted"
    assert result["predictions"][0]["material_id"] == "candidate"

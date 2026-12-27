import json
from pathlib import Path

from polymermcp.jobs import Queue
from polymermcp.server import schemas
from polymermcp.store import Project, restore


def test_queue_backup(tmp_path):
    project = Project(tmp_path / "data", create=True)
    q = Queue(project.root)
    jid = q.submit("fit", {}, "a")
    q.run_one(lambda *_: {"r1": 2})
    project.backup(tmp_path / "copy")
    restore(tmp_path / "copy", tmp_path / "other")
    assert Queue(tmp_path / "other").get(jid)["result"]["r1"] == 2


def test_snapshot():
    assert {"tools": schemas()} == json.loads(Path("schemas/tools.json").read_text(encoding="utf8"))

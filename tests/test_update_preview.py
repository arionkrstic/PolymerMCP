"""Exercise the real update parser and managed switches with synthetic releases only."""

import json
import sys

import pytest
import test_updater as fixtures

from polymermcp import cli
from polymermcp import updater as u
from polymermcp.domain import Problem

isolated = fixtures.isolated
publisher = fixtures.publisher
RC = "0.1.0-rc.1"
PACKAGE = "0.1.0rc1"


def test_preview_to_final_and_offline_rollback(isolated, publisher, monkeypatch, capsys):
    def command(*args):
        monkeypatch.setattr(sys, "argv", ["polymermcp", *args, "--json"])
        assert cli.main() == 0
        return json.loads(capsys.readouterr().out)

    publish, _, _, events = publisher
    publish("0.0.9")
    publish(RC, bundle=fixtures.wheelhouse(PACKAGE))
    assert u.bootstrap(root=isolated)["current"] == "0.0.9"
    state = isolated / "state.json"
    original = state.read_bytes()
    assert command("update", "--check")["status"] == "current"
    events.clear()
    preview = ("update", "--channel", "prerelease", "--version", RC)
    check = command(*preview, "--check")
    assert check["status"] == "available"
    assert len(events) == 1 and events[0].startswith("https://api.github.com/")
    events.clear()
    verified = command(*preview, "--dry-run")
    assert verified["status"] == "verified"
    for result in (check, verified):
        assert (result["current"], result["target"]) == ("0.0.9", RC)
        assert result["tag"] == "v0.1.0-rc.1"
        assert result["package_version"] == PACKAGE
        assert result["repository"] == "arionkrstic/PolymerMCP"
        repo = "https://github.com/arionkrstic/PolymerMCP"
        assert result["release_url"] == result["release_notes"] == f"{repo}/releases/tag/v{RC}"
        assert result["changes"]["compare_url"] == f"{repo}/compare/v0.0.9...v{RC}"
        assert result["changes"]["rollback_version"] == "0.0.9"
        assert result["minimum_free_gib"] == 5
        assert result["requires_python"] == "CPython 3.12"
        assert result["platform"] == u.PLATFORM
        assert result["project_migration"].startswith("none")
    assert [event for event in events if isinstance(event, tuple)] == [
        ("v" + RC, u.STEM + ".json"),
        ("v" + RC, u.STEM + ".zip"),
    ]
    assert state.read_bytes() == original
    assert len(list((isolated / "versions").iterdir())) == 1

    assert command(*preview)["current"] == RC
    candidate = u._state(isolated)["current"]
    assert candidate["version"] == RC
    # The only stable release is older. Neither check nor update should downgrade.
    assert command("update", "--check")["changes"] == {}
    assert command("update")["current"] == RC
    publish("0.1.0")
    assert u.update(check=True, channel="preview")["target"] == "0.1.0"
    assert command("update")["current"] == "0.1.0"
    assert u._state(isolated)["previous"] == candidate
    events.clear()
    monkeypatch.setenv("POLYMERMCP_OFFLINE", "1")
    with pytest.raises(Problem, match="Offline"):
        u.update(channel="preview", dry_run=True, offline=False)
    assert command("rollback")["current"] == RC
    assert u._state(isolated)["current"] == candidate
    assert not events


def test_preview_requires_exact_release_identity(isolated, publisher):
    publish, _, approved, events = publisher
    publish(RC, bundle=fixtures.wheelhouse(PACKAGE))
    for version in ("v" + RC, PACKAGE, "0.1.0-rc.01"):
        with pytest.raises(Problem, match="Invalid release version"):
            u.bootstrap(root=isolated, version=version, channel="preview")
    with pytest.raises(Problem, match="requires preview"):
        u.bootstrap(root=isolated, version=RC)
    assert not events
    with pytest.raises(Problem, match="No matching"):
        u.bootstrap(root=isolated)
    approved.pop(("v" + RC, u.STEM + ".zip"))
    with pytest.raises(Problem, match="unsigned"):
        u.bootstrap(root=isolated, channel="preview")
    assert not isolated.exists()


def test_preview_rejects_final_wheel_under_signed_rc_tag(isolated, publisher):
    publisher[0](RC, bundle=fixtures.wheelhouse("0.1.0"))
    with pytest.raises(Problem, match="Wrong application wheel"):
        u.bootstrap(root=isolated, channel="preview")
    assert not isolated.exists()


@pytest.mark.parametrize("operation", ["update", "rollback"])
def test_conflicting_doctor_version_blocks_switch(isolated, publisher, monkeypatch, operation):
    publish, *_ = publisher
    monkeypatch.setattr(u, "_install", lambda env, *_: (env / "app").touch())
    publish(RC, bundle=fixtures.wheelhouse(PACKAGE))
    publish("0.1.0")
    with monkeypatch.context() as setup:
        setup.setattr(u, "_smoke", lambda *_: None)
        if operation == "rollback":
            u.bootstrap(root=isolated, channel="preview", version=RC)
            u.update()
        else:
            publish("0.0.9")
            u.bootstrap(root=isolated, version="0.0.9")
    state = isolated / "state.json"
    before = state.read_bytes()
    responses = iter(
        [
            b"PolymerMCP 0.1.0rc1",
            b'{"ok":true,"mcp_initialized":true,"version":"0.1.0"}',
            b'{"ok":true,"matched":true}',
        ]
    )
    monkeypatch.setattr(u, "_run", lambda *_: next(responses))
    with pytest.raises(Problem, match="smoke"):
        if operation == "rollback":
            u.rollback()
        else:
            u.update(channel="preview", version=RC)
    assert state.read_bytes() == before

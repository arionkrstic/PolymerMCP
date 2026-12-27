"""Managed install regressions using only the synthetic, byte-approved test publisher."""

import io
import json
import os
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import test_updater as fixtures
from filelock import FileLock

from polymermcp import updater as u
from polymermcp.domain import Problem

isolated = fixtures.isolated
publisher = fixtures.publisher


@pytest.fixture
def managed(isolated, publisher, monkeypatch):
    publish, _, _, events = publisher

    # Stand in for venv creation and the CLI, not discovery, verification or state changes.
    def install(env, wheels, work):
        (env / "app").write_bytes(wheels[0].read_bytes())

    monkeypatch.setattr(u, "_install", install)
    monkeypatch.setattr(u, "_smoke", lambda *args: None)
    publish("1.0.0")
    u.bootstrap(root=isolated)
    events.clear()
    return isolated


@pytest.mark.parametrize("bad", ["empty-spec", "utf16", "wheel-python"])
def test_dry_run_rejects_incompatible_latest(managed, publisher, bad):
    publish, files, approved, events = publisher
    publish("1.1.0")
    version = "1.2.0"
    if bad == "wheel-python":
        bundle = io.BytesIO()
        wheel = io.BytesIO()
        with ZipFile(io.BytesIO(fixtures.wheelhouse(version))) as outer:
            (name,) = outer.namelist()
            with ZipFile(io.BytesIO(outer.read(name))) as src, ZipFile(wheel, "w") as out:
                for entry in src.namelist():
                    content = src.read(entry)
                    if entry.endswith("/METADATA"):
                        content += b"Requires-Python: >=3.13\n"
                    out.writestr(entry, content)
        with ZipFile(bundle, "w") as outer:
            outer.writestr(name, wheel.getvalue())
        publish(version, bundle=bundle.getvalue())
    elif bad == "utf16":
        publish(version)
        key = ("v" + version, u.STEM + ".json")
        files[key] = approved[key] = files[key].decode().encode("utf-16")
    else:
        publish(version, python=" , ")
    state = managed / "state.json"
    before = state.read_bytes()
    assert u.update(check=True)["target"] == version
    with pytest.raises(Problem):
        u.update(dry_run=True)
    assert state.read_bytes() == before
    assert ("v" + version, u.STEM + ".json") in events
    assert not any("v1.1.0" in event for event in events)


def test_preview_selects_highest_semver_and_accepts_pep440_wheel(managed, publisher):
    publish, *_ = publisher
    publish("2.0.0-rc.11", bundle=fixtures.wheelhouse("2.0.0rc11"))
    publish("2.0.0-rc.2", bundle=fixtures.wheelhouse("2.0.0rc2"))
    publish("1.9.0")
    assert u.update(check=True)["target"] == "1.9.0"
    preview = u.update(dry_run=True, channel="preview")
    assert (preview["status"], preview["target"]) == ("verified", "2.0.0-rc.11")
    assert u.update(check=True, channel="preview", version="2.0.0-rc.2")["target"] == "2.0.0-rc.2"


def test_ambiguous_smoke_result_cannot_activate(isolated, publisher, monkeypatch):
    publisher[0]("1.0.0")
    monkeypatch.setattr(u, "_install", lambda env, *_: (env / "app").touch())
    results = iter(
        [
            b"polymermcp 1.0.0",
            b'{"ok":false,"ok":true,"mcp_initialized":true}',
            b'{"ok":true,"matched":true}',
        ]
    )
    monkeypatch.setattr(u, "_run", lambda *args: next(results))
    with pytest.raises(Problem):
        u.bootstrap(root=isolated)
    assert not isolated.exists()


@pytest.mark.parametrize("operation", ["update", "rollback"])
def test_smoke_cannot_publish_changed_files(managed, publisher, monkeypatch, operation):
    publisher[0]("2.0.0")
    if operation == "rollback":
        u.update()
    state = managed / "state.json"
    before = state.read_bytes()

    def smoke(env, version, work):
        (env / "app").unlink()  # A successful probe left an unusable environment.

    monkeypatch.setattr(u, "_smoke", smoke)
    with pytest.raises(Problem, match="changed"):
        getattr(u, operation)()
    assert state.read_bytes() == before
    u._validated(managed, json.loads(before)["current"])


def test_rollback_is_not_successful_without_a_distinct_previous(managed):
    path = managed / "state.json"
    state = json.loads(path.read_bytes())
    state["previous"] = state["current"]
    path.write_text(json.dumps(state))
    before = path.read_bytes()
    with pytest.raises(Problem):
        u.rollback()
    assert path.read_bytes() == before


@pytest.mark.parametrize("first", [True, False])
def test_late_commit_error_does_not_delete_published_tree(isolated, publisher, monkeypatch, first):
    publish, *_ = publisher
    monkeypatch.setattr(u, "_install", lambda env, *_: (env / "app").touch())
    monkeypatch.setattr(u, "_smoke", lambda *args: None)
    if not first:
        publish("1.0.0")
        u.bootstrap(root=isolated)
    publish("2.0.0")
    replace = os.replace

    def interrupted(src, dest):
        replace(src, dest)
        raise InterruptedError("after publication")

    monkeypatch.setattr(os, "replace", interrupted)
    with pytest.raises(Problem):
        u.bootstrap(root=isolated) if first else u.update()
    state = u._state(isolated)
    assert state["current"]["version"] == "2.0.0"
    u._validated(isolated, state["current"])
    if not first:
        u._validated(isolated, state["previous"])


def test_failed_bootstrap_preserves_unrelated_files(isolated, publisher, monkeypatch):
    publisher[0]("1.0.0")
    unrelated = isolated / "keep.txt"

    def interrupted(*args):
        unrelated.write_bytes(b"keep")
        raise InterruptedError

    monkeypatch.setattr(u, "_install", interrupted)
    with pytest.raises(Problem):
        u.bootstrap(root=isolated)
    assert unrelated.read_bytes() == b"keep"


def test_commit_collision_preserves_existing_file(managed, monkeypatch):
    stale = managed / ("a" * 32 + ".tmp")
    stale.write_bytes(b"keep")
    monkeypatch.setattr(u, "uuid4", lambda: SimpleNamespace(hex=stale.stem))
    with pytest.raises(FileExistsError):
        u._commit(managed, {})
    assert stale.read_bytes() == b"keep"


def test_registered_worker_can_start_during_check(managed, monkeypatch):
    handoff = u._register_job()
    monkeypatch.setenv("POLYMERMCP_HANDOFF", handoff.name)
    with FileLock(managed / "update.lock"), u.active_job():
        assert any((managed / "busy").iterdir())
    assert not list((managed / "busy").iterdir())


def test_handoff_has_one_owner_and_blocks_switching_until_exit(managed, monkeypatch):
    handoff = u._register_job()
    monkeypatch.setenv("POLYMERMCP_HANDOFF", handoff.name)
    with u.active_job():
        monkeypatch.setenv("POLYMERMCP_HANDOFF", handoff.name)
        with pytest.raises(Problem), u.active_job():
            pytest.fail("handoff reused")
        with pytest.raises(Problem, match="active"):
            u.update()
    assert u.update()["status"] == "current"


def test_launcher_classifies_command_after_common_options(managed, monkeypatch):
    monkeypatch.setenv("POLYMERMCP_HANDOFF", "job-" + "a" * 32)
    children = []

    def spawn(command, env):
        children.append(env)
        return SimpleNamespace(wait=lambda: 0, poll=lambda: 0)

    monkeypatch.setattr(u.subprocess, "Popen", spawn)
    u._launch(managed, ["--json", "rollback"])
    u._launch(managed, ["--project", "rollback", "serve"])
    assert children[0]["POLYMERMCP_SWITCH_OWNER"].startswith("process-")
    assert "POLYMERMCP_SWITCH_OWNER" not in children[1]
    assert all("POLYMERMCP_HANDOFF" not in env for env in children)

"""Shared model store (D-029) against an in-memory fake of the GitHub Git data API."""
import base64
import hashlib
import json

import pytest

from beam_project.training import shared_store
from beam_project.training.shared_store import Store, git_blob_sha


class FakeGitHub:
    """Blobs, trees, commits and one branch ref, with the semantics the store relies on."""

    def __init__(self):
        self.objects = {}
        self.refs = {}
        self.moves = 0  # simulate another writer moving the branch before our PATCH

    def _put(self, obj):
        sha = hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()
        self.objects[sha] = obj
        return sha

    def _flat(self, tree_sha):
        return dict(self.objects[tree_sha]["files"]) if tree_sha else {}

    def call(self, method, path, payload=None):
        if method == "GET" and path == "":
            return {}  # the repository is visible to the token
        if method == "GET" and path.startswith("git/ref/heads/"):
            sha = self.refs.get(path.removeprefix("git/ref/heads/"))
            return {"object": {"sha": sha}} if sha else None
        if method == "GET" and path.startswith("git/commits/"):
            return self.objects[path.removeprefix("git/commits/")]
        if method == "GET" and path.startswith("git/trees/"):
            files = self._flat(path.removeprefix("git/trees/").split("?")[0])
            return {"tree": [dict(path=p, sha=s, type="blob") for p, s in files.items()]}
        if method == "GET" and path.startswith("git/blobs/"):
            return {"content": self.objects[path.removeprefix("git/blobs/")]["content"]}
        if method == "POST" and path == "git/blobs":
            data = base64.b64decode(payload["content"])
            sha = git_blob_sha(data)
            self.objects[sha] = {"content": payload["content"]}
            return {"sha": sha}
        if method == "POST" and path == "git/trees":
            files = self._flat(payload.get("base_tree"))
            for entry in payload["tree"]:
                if entry["sha"] is None:
                    files.pop(entry["path"], None)
                else:
                    files[entry["path"]] = entry["sha"]
            return {"sha": self._put({"files": files})}
        if method == "POST" and path == "git/commits":
            return {"sha": self._put({"tree": {"sha": payload["tree"]}, "parents": payload["parents"],
                                      "message": payload["message"]})}
        if method == "POST" and path == "git/refs":
            self.refs[payload["ref"].removeprefix("refs/heads/")] = payload["sha"]
            return {}
        if method == "PATCH" and path.startswith("git/refs/heads/"):
            branch = path.removeprefix("git/refs/heads/")
            if self.moves:
                self.moves -= 1
                other = self._put({"tree": self.objects[self.refs[branch]]["tree"], "parents": [self.refs[branch]],
                                   "message": "someone else"})
                self.refs[branch] = other
                raise shared_store._Conflict("not a fast forward")
            if self.refs[branch] not in self.objects[payload["sha"]]["parents"]:
                raise shared_store._Conflict("not a fast forward")
            self.refs[branch] = payload["sha"]
            return {}
        raise AssertionError(f"unexpected call {method} {path}")


@pytest.fixture
def github():
    return FakeGitHub()


def make_store(github, root):
    store = Store("team/models", "token", "main", root)
    store.call = github.call
    return store


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_push_pull_roundtrip_and_delete(github, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    run = a / "runs/load_identifier/20261205-120000_x"
    write(run / "best.pt", "weights")
    write(run / "history.json", "[]")
    write(a / "library/active.json", '{"loads": "run:20261205-120000_x"}')
    write(a / "load_identifier/best.pt", "baseline is versioned in the code repository, not shared")

    store_a = make_store(github, a)
    assert store_a.push(paths=[run, a / "library/active.json"], message="first") is not None
    assert set(store_a.remote_files()) == {"runs/load_identifier/20261205-120000_x/best.pt",
                                           "runs/load_identifier/20261205-120000_x/history.json",
                                           "library/active.json"}
    assert store_a.push(paths=[run], message="unchanged") is None  # nothing differs

    store_b = make_store(github, b)
    assert store_b.pull() == 3
    assert (b / "runs/load_identifier/20261205-120000_x/best.pt").read_text() == "weights"
    assert store_b.pull() == 0  # already identical

    store_a.push(deleted=[run], message="delete")
    assert set(store_a.remote_files()) == {"library/active.json"}


def test_push_retries_when_branch_moved(github, tmp_path):
    store = make_store(github, tmp_path)
    store.push(paths=[write(tmp_path / "library/active.json", "{}")])
    github.moves = 1
    write(tmp_path / "library/active.json", '{"loads": "baseline:load_identifier"}')
    assert store.push(paths=[tmp_path / "library/active.json"]) is not None
    remote = store.remote_files()
    assert remote["library/active.json"] == git_blob_sha(b'{"loads": "baseline:load_identifier"}')


def test_helpers_are_noops_without_configuration(monkeypatch, tmp_path):
    monkeypatch.delenv("MODEL_STORE_REPO", raising=False)
    monkeypatch.delenv("MODEL_STORE_TOKEN", raising=False)
    assert not shared_store.is_configured()
    assert shared_store.restore(tmp_path) is None
    assert shared_store.publish(tmp_path, "x", tmp_path) is None


def test_runs_module_publishes_library_changes(monkeypatch, github, tmp_path):
    from beam_project.training import runs

    monkeypatch.setenv("MODEL_STORE_REPO", "team/models")
    monkeypatch.setenv("MODEL_STORE_TOKEN", "token")
    monkeypatch.setattr(Store, "call", lambda self, *args: github.call(*args))
    run_dir = write(runs.runs_dir("loads", tmp_path) / "20261205-1_x" / "best.pt", "w").parent
    run = runs.Run("loads", run_dir, "run")
    saved = runs.save_to_library(run, "Mój model", root=tmp_path)
    runs.set_active(saved, root=tmp_path)
    remote = make_store(github, tmp_path).remote_files()
    assert "library/load_identifier/m-j-model/card.json" in remote
    assert "library/active.json" in remote
    assert shared_store.STATUS["error"] is None


def test_store_errors_do_not_break_the_app(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_STORE_REPO", "team/models")
    monkeypatch.setenv("MODEL_STORE_TOKEN", "token")

    def offline(self, *args):
        raise ConnectionError("offline")

    monkeypatch.setattr(Store, "call", offline)
    assert shared_store.restore(tmp_path) is None
    assert "offline" in shared_store.STATUS["error"]


def test_token_without_access_is_reported_instead_of_an_empty_store(monkeypatch, tmp_path):
    """GitHub hides a private repository behind 404, also for its branch."""
    monkeypatch.setenv("MODEL_STORE_REPO", "team/models")
    monkeypatch.setenv("MODEL_STORE_TOKEN", "valid-but-not-for-this-repository")
    monkeypatch.setattr(Store, "call", lambda self, method, path, payload=None: None)
    assert shared_store.restore(tmp_path) is None
    assert "nie ma dostępu" in shared_store.STATUS["error"]

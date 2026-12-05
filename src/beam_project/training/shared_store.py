"""Shared, persistent storage of trained models in a GitHub repository (DECISIONS.md D-029).

The hosted application runs in a container whose disk is wiped on every restart, and a team shares it. Every
change under ``artifacts/runs/`` and ``artifacts/library/`` (finished training, a model saved to the library,
a deletion, the active-model switch) is therefore committed to a branch of a GitHub repository, and the
application restores that branch when it starts. The same configuration on a team member's computer makes
local training visible to the others.

Configuration (environment variables; on Streamlit Community Cloud they are root-level secrets):

* ``MODEL_STORE_REPO`` - ``owner/name`` of the storage repository;
* ``MODEL_STORE_TOKEN`` - fine-grained token with *Contents: read and write* on that repository only;
* ``MODEL_STORE_BRANCH`` - optional, default ``main``.

Without the repository or the token every function is a no-op and the application keeps its files locally.
Only the Git data API is used (blobs, trees, commits, refs), so one change of many files is one commit and no
Git executable is needed. Files are compared by their Git blob SHA-1, so restoring downloads only what differs.
"""
import base64
import hashlib
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from beam_project.training.runs import ARTIFACTS

SHARED_FOLDERS = ("runs", "library")
API = "https://api.github.com"
_LOCK = threading.Lock()
STATUS = {"configured": False, "last_sync": None, "error": None}


class StoreError(RuntimeError):
    pass


def git_blob_sha(data):
    """SHA-1 Git gives a file with these bytes (``git hash-object``)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _shared(rel):
    return rel.split("/", 1)[0] in SHARED_FOLDERS


@dataclass
class Store:
    repo: str
    token: str
    branch: str = "main"
    root: Path = field(default_factory=lambda: ARTIFACTS)

    @classmethod
    def from_env(cls, root=None):
        repo, token = os.environ.get("MODEL_STORE_REPO", "").strip(), os.environ.get("MODEL_STORE_TOKEN", "").strip()
        if not repo or not token:
            return None
        return cls(repo, token, os.environ.get("MODEL_STORE_BRANCH", "").strip() or "main", Path(root or ARTIFACTS))

    # ------------------------------------------------------------------ HTTP (replaced by a fake in tests)

    def call(self, method, path, payload=None):
        """One GitHub REST call on the repository; returns the decoded JSON, or None for 404 on GET/PATCH."""
        import requests

        response = requests.request(
            method, f"{API}/repos/{self.repo}/{path}", json=payload, timeout=120,
            headers={"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json",
                     "X-GitHub-Api-Version": "2022-11-28"})
        if response.status_code == 404:
            return None
        if response.status_code == 422 and method == "PATCH":
            raise _Conflict(response.text)
        if response.status_code >= 400:
            raise StoreError(f"GitHub {method} {path}: {response.status_code} {response.text[:200]}")
        return response.json() if response.content else None

    # ------------------------------------------------------------------ branch state

    def _head(self):
        ref = self.call("GET", f"git/ref/heads/{self.branch}")
        return ref["object"]["sha"] if ref else None

    def remote_files(self, head=None):
        """``{path: blob sha}`` of the shared folders at the branch head (empty when the branch is new)."""
        head = head or self._head()
        if head is None:
            return {}
        tree = self.call("GET", f"git/commits/{head}")["tree"]["sha"]
        listing = self.call("GET", f"git/trees/{tree}?recursive=1")
        return {e["path"]: e["sha"] for e in listing["tree"] if e["type"] == "blob" and _shared(e["path"])}

    # ------------------------------------------------------------------ restore

    def pull(self):
        """Download files that are missing locally or differ; local-only files are kept. Returns their count."""
        count = 0
        for rel, sha in self.remote_files().items():
            target = self.root / rel
            if target.is_file() and git_blob_sha(target.read_bytes()) == sha:
                continue
            blob = self.call("GET", f"git/blobs/{sha}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(base64.b64decode(blob["content"]))
            count += 1
        return count

    # ------------------------------------------------------------------ publish

    def push(self, paths=(), deleted=(), message="Update shared models"):
        """Commit the current local content of ``paths`` (files or folders under root) and remove ``deleted`` folders.

        Retries when someone else moved the branch in the meantime. Returns the new commit SHA, or None when
        nothing changed.
        """
        for attempt in range(4):
            head = self._head()
            remote = self.remote_files(head)
            entries = []
            for item in map(Path, paths):
                files = [item] if item.is_file() else sorted(p for p in item.rglob("*") if p.is_file())
                for path in files:
                    rel = path.relative_to(self.root).as_posix()
                    data = path.read_bytes()
                    if remote.get(rel) == git_blob_sha(data):
                        continue
                    blob = self.call("POST", "git/blobs",
                                     dict(content=base64.b64encode(data).decode("ascii"), encoding="base64"))
                    entries.append(dict(path=rel, mode="100644", type="blob", sha=blob["sha"]))
            for folder in deleted:
                prefix = Path(folder).relative_to(self.root).as_posix() + "/"
                entries += [dict(path=rel, mode="100644", type="blob", sha=None)
                            for rel in remote if rel.startswith(prefix)]
            if not entries:
                return None
            base = self.call("GET", f"git/commits/{head}")["tree"]["sha"] if head else None
            tree = self.call("POST", "git/trees", dict(tree=entries, **({"base_tree": base} if base else {})))
            commit = self.call("POST", "git/commits",
                               dict(message=message, tree=tree["sha"], parents=[head] if head else []))
            try:
                if head is None:
                    self.call("POST", "git/refs", dict(ref=f"refs/heads/{self.branch}", sha=commit["sha"]))
                else:
                    self.call("PATCH", f"git/refs/heads/{self.branch}", dict(sha=commit["sha"], force=False))
                return commit["sha"]
            except (_Conflict, StoreError):
                if attempt == 3:
                    raise
                time.sleep(0.5 * (attempt + 1))
        return None


class _Conflict(StoreError):
    pass


# ---------------------------------------------------------------------- module-level helpers used by the app

def _run(action, root=None):
    store = Store.from_env(root)
    STATUS["configured"] = store is not None
    if store is None:
        return None
    try:
        with _LOCK:
            result = action(store)
        STATUS.update(last_sync=time.strftime("%Y-%m-%d %H:%M:%S"), error=None)
        return result
    except Exception as err:  # never break training or the UI because the store is unreachable
        STATUS["error"] = f"{type(err).__name__}: {err}"
        return None


def is_configured():
    return Store.from_env() is not None


def restore(root=None):
    """Bring shared runs, library models and the active-model choice to this machine."""
    return _run(lambda s: s.pull(), root)


def publish(path, message, root=None):
    """Upload a run or library folder, or a single file such as ``library/active.json``, after it changed."""
    def action(store):
        if not Path(path).resolve().is_relative_to(store.root.resolve()):
            return None  # e.g. a test run in a temporary folder
        return store.push(paths=[path], message=message)
    return _run(action, root)


def unpublish(folder, message, root=None):
    """Remove a deleted run or library folder from the store."""
    def action(store):
        if not Path(folder).resolve().is_relative_to(store.root.resolve()):
            return None
        return store.push(deleted=[folder], message=message)
    return _run(action, root)

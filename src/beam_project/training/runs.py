"""Registry of trained models: the CLI baseline, scratch runs from the web app and the model library.

Layout under ``artifacts/`` (``runs/`` and ``library/`` are not versioned in the code repository):

* ``load_identifier/`` - baseline checkpoint trained with the CLI;
* ``runs/<kind>/<timestamp>_<label>/`` - every training started from the web application;
* ``library/<kind>/<slug>/`` - models the user decided to keep: a copy of the run plus ``card.json``
  (title, note, time), cached evaluations and PNG charts, so they can be compared and switched quickly;
* ``library/active.json`` - which model each app view uses (key per model kind).

When the shared store is configured (``shared_store``, D-029), every change of ``runs/`` and ``library/`` made
here is also committed to the team's storage repository.
"""
import json
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parents[3] / "artifacts"


@dataclass(frozen=True)
class ModelKind:
    key: str
    label: str
    folder: str


KINDS = {
    "loads": ModelKind("loads", "Identyfikator obciążeń (ANN)", "load_identifier"),
}
MODEL_FORMAT = 3  # networks of the current architecture (D-031); equals load_identifier.CHECKPOINT_VERSION
ORIGIN_LABELS = {"baseline": "model bazowy", "library": "biblioteka", "run": "przebieg"}


def baseline_dir(kind, root=None):
    return Path(root or ARTIFACTS) / KINDS[kind].folder


def runs_dir(kind, root=None):
    return Path(root or ARTIFACTS) / "runs" / KINDS[kind].folder


def library_dir(kind, root=None):
    return Path(root or ARTIFACTS) / "library" / KINDS[kind].folder


@dataclass(frozen=True)
class Run:
    kind: str
    path: Path
    origin: str  # "baseline" | "library" | "run"

    @property
    def key(self):
        return f"{self.origin}:{self.path.name}"

    @property
    def checkpoint(self):
        return self.path / "best.pt"

    @cached_property
    def metadata(self):
        return _read_json(self.path / "run_metadata.json", {})

    @cached_property
    def card(self):
        return _read_json(self.path / "card.json", {})

    @cached_property
    def metrics(self):
        return _read_json(self.path / "metrics.json", {})

    @property
    def name(self):
        if self.card.get("title"):
            return self.card["title"]
        if self.origin == "baseline":
            return "Model bazowy (CLI)"
        return self.path.name

    @property
    def label(self):
        return f"{self.name} · {ORIGIN_LABELS[self.origin]}"

    @property
    def summary(self):
        return self.metadata.get("extra", {})

    @property
    def compatible(self):
        """False for networks of the former classifier architecture (D-031), which can no longer be loaded."""
        return self.summary.get("model_format") == MODEL_FORMAT

    @property
    def created(self):
        return self.metadata.get("timestamp_utc", "")

    @property
    def source(self):
        """Dataset folder relative to the project, e.g. ``data/target``.

        Runs started from the web application store an absolute path; mapping it back to ``data/...`` keeps
        library models usable after the project folder is moved or copied to another computer.
        """
        raw = str(self.summary.get("source") or "data/target")
        parts = re.split(r"[\\/]+", raw)  # Windows or POSIX separators, whatever system wrote the run
        if "data" in parts:
            return Path(*parts[len(parts) - 1 - parts[::-1].index("data"):])
        return Path(raw)

    @cached_property
    def history(self):
        """Per-epoch records."""
        return _read_json(self.path / "history.json", [])

    @property
    def hyperparameters(self):
        hp = self.summary.get("hyperparameters")
        if hp:
            return hp
        from beam_project.training.hyperparams import load_hyperparameters
        if self.metadata.get("config"):
            return load_hyperparameters(self.metadata["config"])
        return {}

    @property
    def best_epoch(self):
        return self.summary.get("best_epoch") or self.metrics.get("best_epoch")


def _read_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def list_runs(kind, root=None):
    """Usable models: baseline first, then library models, then scratch runs; newest first within a group."""
    return [run for run in _all_runs(kind, root) if run.compatible]


def legacy_runs(kind, root=None):
    """Stored models of the former classifier architecture; listed only so the user can delete them."""
    return [run for run in _all_runs(kind, root) if not run.compatible]


def _all_runs(kind, root=None):
    runs = []
    base = baseline_dir(kind, root)
    if (base / "best.pt").is_file():
        runs.append(Run(kind, base, "baseline"))
    for origin, folder in (("library", library_dir(kind, root)), ("run", runs_dir(kind, root))):
        if folder.is_dir():
            found = [Run(kind, p, origin) for p in folder.iterdir() if (p / "best.pt").is_file()]
            runs += sorted(found, key=lambda r: r.path.name, reverse=True)
    return runs


def get_run(kind, key, root=None):
    return next((run for run in list_runs(kind, root) if run.key == key), None)


def slug(text):
    text = re.sub(r"[^0-9A-Za-z_-]+", "-", text.strip()).strip("-").lower()
    return text[:40] or "model"


def new_run_path(kind, label="", root=None):
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return runs_dir(kind, root) / (f"{stamp}_{slug(label)}" if label else stamp)


def save_to_library(run, title, note="", files=None, root=None):
    """Copy a run to the library with a model card and extra files (``name -> bytes | dict``)."""
    if not title.strip():
        raise ValueError("podaj nazwę modelu")
    dest = library_dir(run.kind, root) / slug(title)
    if dest.exists():
        raise FileExistsError(f"Model o nazwie „{title}” już istnieje w bibliotece.")
    shutil.copytree(run.path, dest)
    card = dict(title=title.strip(), note=note.strip(), saved_at=datetime.now().isoformat(timespec="seconds"),
                source_run=run.key)
    (dest / "card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, content in (files or {}).items():
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content if isinstance(content, str) else json.dumps(content, indent=2, default=float),
                              encoding="utf-8")
    _share().publish(dest, f"Library: save {KINDS[run.kind].folder}/{dest.name}", root)
    return Run(run.kind, dest, "library")


def delete_run(run):
    if run.origin == "baseline":
        raise ValueError("model bazowy usuwa się ręcznie")
    shutil.rmtree(run.path)
    _share().unpublish(run.path, f"Delete {run.origin} {KINDS[run.kind].folder}/{run.path.name}")


def _active_file(root=None):
    return Path(root or ARTIFACTS) / "library" / "active.json"


def active_run(kind, root=None):
    """Model used by the app views; falls back to the baseline (or the first available run)."""
    runs = list_runs(kind, root)
    key = _read_json(_active_file(root), {}).get(kind)
    return next((r for r in runs if r.key == key), runs[0] if runs else None)


def set_active(run, root=None):
    path = _active_file(root)
    state = _read_json(path, {})
    state[run.kind] = run.key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    _share().publish(path, f"Active {KINDS[run.kind].folder}: {run.key}", root)


def _share():
    from beam_project.training import shared_store  # imports this module; loaded lazily to avoid a cycle
    return shared_store

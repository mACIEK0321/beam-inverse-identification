"""Publish complete dataset directories without overwriting an earlier run."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def output_directory(destination: Path):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Dataset output already exists: {destination}. Choose a fresh --out.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp) / "dataset"
        staging.mkdir()
        yield staging
        staging.rename(destination)

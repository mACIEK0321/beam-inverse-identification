"""Background training job, so the web application stays responsive while a network trains."""
import threading
import time
import traceback
from pathlib import Path


class TrainingJob:
    """Runs ``target(progress=..., should_stop=..., **kwargs)`` in a daemon thread.

    ``kwargs`` must contain ``out`` (the run folder); it is passed to the target and kept as ``self.out``.
    The history list is appended by the worker and only read by the UI, which is safe under the GIL.
    """

    def __init__(self, kind, target, max_epochs, hyperparameters, **kwargs):
        self.kind = kind
        self.out = kwargs["out"]
        self.max_epochs = max_epochs
        self.hyperparameters = hyperparameters
        self.history = []
        self.status = "running"
        self.error = None
        self.result = None
        self.started = time.time()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(target, kwargs), daemon=True)
        self._thread.start()

    def _run(self, target, kwargs):
        try:
            self.result = target(progress=self.history.append, should_stop=self._stop.is_set, **kwargs)
            self.status = "stopped" if self._stop.is_set() else "finished"
            if (Path(self.out) / "best.pt").is_file():  # share the finished run with the team (D-029)
                from beam_project.training import shared_store
                shared_store.publish(self.out, f"Run: {self.kind} {Path(self.out).name} ({self.status})")
        except Exception as err:  # reported in the UI
            self.error = "".join(traceback.format_exception_only(err)).strip()
            self.details = traceback.format_exc()
            self.status = "failed"

    def stop(self):
        self._stop.set()

    @property
    def running(self):
        return self.status == "running"

    @property
    def elapsed(self):
        return time.time() - self.started

    def join(self, timeout=None):
        self._thread.join(timeout)

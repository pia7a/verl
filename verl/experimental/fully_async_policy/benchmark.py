"""Optional host-side phase timing for complete-RL benchmark comparisons."""

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


class AsyncBenchmark:
    def __init__(self, directory):
        self.directory = Path(directory) if directory else None
        self.events = []
        self.steps = []

    @contextmanager
    def span(self, name, step):
        if self.directory is None:
            yield
            return
        start = time.time_ns() // 1000
        try:
            yield
        finally:
            self.events.append(dict(name=name, cat="trainer_phase", ph="X", pid=os.getpid(), tid="trainer",
                                    ts=start, dur=time.time_ns() // 1000 - start, args=dict(step=step)))

    def save_step(self, step, metrics):
        if self.directory is None:
            return
        self.steps.append(dict(step=step, **metrics))
        self.directory.mkdir(parents=True, exist_ok=True)
        for name, value in (("benchmark_steps.json", self.steps),
                            ("trainer.perfetto.json", dict(traceEvents=self.events))):
            target = self.directory / name
            temporary = target.with_suffix(target.suffix + ".tmp")
            temporary.write_text(json.dumps(value, indent=2, default=_json_default) + "\n")
            temporary.replace(target)

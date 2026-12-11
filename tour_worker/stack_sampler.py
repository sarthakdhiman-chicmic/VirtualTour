"""Where a render's wall time goes, from inside the process (tuning: request stack_profile).

A profiler that reads another process's stacks (py-spy) needs ptrace, which a RunPod container does not grant.
This samples every thread's Python stack from inside, every INTERVAL_S: each sample counts the line a thread is
on (the innermost frame in our code, and the innermost frame of all) - a thread waiting in C (a GPU sync, a lock,
a pipe write) shows on the Python line that called it. The summary: the most-sampled lines with their share of
the samples, per thread group (the render's chunk threads, the rest)."""
from __future__ import annotations

import collections
import os
import sys
import threading
import time

INTERVAL_S = 0.005
OURS = os.sep + "tour_worker" + os.sep


def _where(frame) -> tuple[str, str]:
    """(innermost frame in our code, innermost frame) as 'file.py:line func'."""
    leaf = f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno} {frame.f_code.co_name}"
    f = frame
    while f is not None and OURS not in f.f_code.co_filename:
        f = f.f_back
    ours = leaf if f is None else f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno} {f.f_code.co_name}"
    return ours, leaf


class StackSampler:
    def __init__(self, interval_s: float = INTERVAL_S):
        self.interval_s = interval_s
        self.samples = 0
        self.ours: collections.Counter = collections.Counter()
        self.leaf: collections.Counter = collections.Counter()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="stack-sampler", daemon=True)

    def _run(self) -> None:
        me = threading.get_ident()
        names = {}
        while not self._stop.is_set():
            names.update({t.ident: t.name for t in threading.enumerate()})
            for ident, frame in sys._current_frames().items():
                if ident == me:
                    continue
                name = names.get(ident, "?")
                group = "chunk" if name.startswith("ThreadPoolExecutor") else name
                ours, leaf = _where(frame)
                self.ours[(group, ours)] += 1
                self.leaf[(group, leaf)] += 1
            self.samples += 1
            time.sleep(self.interval_s)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2)

    def summary(self, top: int = 30) -> dict:
        """{"samples", "interval_s", "ours": [[group, line, share], ...], "leaf": [...]}: share = the fraction of
        the sampling instants a thread of that group was on that line (several chunk threads can add past 1)."""
        n = max(1, self.samples)
        fmt = lambda c: [[g, line, round(k / n, 3)] for (g, line), k in c.most_common(top)]   # noqa: E731
        return {"samples": self.samples, "interval_s": self.interval_s, "ours": fmt(self.ours), "leaf": fmt(self.leaf)}

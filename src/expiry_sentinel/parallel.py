"""Worker processes that start the same way on every platform."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context


def worker_pool(workers: int) -> ProcessPoolExecutor:
    """A process pool that always spawns.

    Polars runs its own threads, and a forked child can inherit their locks and deadlock. Linux defaults
    to `fork` before Python 3.14 and to `forkserver` from 3.14; Windows and macOS spawn.
    """

    return ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))

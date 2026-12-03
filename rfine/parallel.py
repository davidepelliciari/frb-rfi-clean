"""
Parallel execution of the block loops of the steps.

Each step processes the file in blocks that are independent once the global quantities (statistics,
masks, families, ...) are known. A block is processed by a worker process, which reads its input
region, computes, and writes its output region directly into the (pre-allocated) output file; the
main process only collects small per-block summaries, in block order.

Random numbers (noise used to replace data, dithering) are drawn from a stream that depends only on
the seed, the step and the block index (`block_rng`), so the output is identical for any number of
processes, including nproc = 1.

Notes:
  * each worker uses one thread: set OMP_NUM_THREADS=1 (and OPENBLAS/MKL_NUM_THREADS=1) before
    starting, otherwise the numerical libraries may start several threads per process;
  * at most 2 * nproc blocks are in flight, so the memory use is bounded (~ 2 * nproc block buffers).
"""
from __future__ import annotations

import multiprocessing as mp
import os
from collections import deque

import numpy as np

_CTX = {}


def block_rng(seed: int, step: int, index: int) -> np.random.Generator:
    """Random generator for block `index` of step `step`: independent of the order and of the process."""
    return np.random.default_rng([int(seed), int(step), int(index)])


def _init(ctx):
    _CTX.clear()
    _CTX.update(ctx)


def context():
    """Global (read-only) quantities given to `run_blocks`, available inside the worker function."""
    return _CTX


def _call(args):
    func, item = args
    return func(item)


def run_blocks(func, items, nproc: int = 1, ctx: dict | None = None):
    """Yield func(item) for every item, in the order of `items`.

    func must be a module-level function; `ctx` (a dict of read-only global quantities) is sent once to
    every worker and is returned there by context(). With nproc <= 1 everything runs in this process."""
    items = list(items)
    if nproc <= 1 or len(items) <= 1:
        old = dict(_CTX)
        _init(ctx or {})
        try:
            for it in items:
                yield func(it)
        finally:
            _init(old)
        return
    method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    pool = mp.get_context(method).Pool(processes=int(nproc), initializer=_init, initargs=(ctx or {},))
    try:
        pending = deque()
        it = iter(items)
        for _ in range(2 * int(nproc)):
            try:
                pending.append(pool.apply_async(_call, ((func, next(it)),)))
            except StopIteration:
                break
        while pending:
            res = pending.popleft().get()
            try:
                pending.append(pool.apply_async(_call, ((func, next(it)),)))
            except StopIteration:
                pass
            yield res
        pool.close()
    except BaseException:
        pool.terminate()
        raise
    finally:
        pool.join()


def preallocate(path, header: bytes, data_bytes: int):
    """Create the output file with its header and the full size, so that blocks can be written at any offset."""
    with open(path, "wb") as f:
        f.write(header)
        f.truncate(len(header) + int(data_bytes))


def write_at(path, offset: int, data: bytes):
    """Write `data` at byte `offset` of an existing file (used by the workers)."""
    fd = os.open(str(path), os.O_WRONLY)
    try:
        mv = memoryview(data)
        done = 0
        while done < len(mv):
            done += os.pwrite(fd, mv[done:], offset + done)
    finally:
        os.close(fd)


def default_nproc() -> int:
    """Number of CPUs available to this process."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1

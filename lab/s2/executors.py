"""Section 2 · ways to run N tasks.  YOU EDIT THIS FILE.

Every runner takes the same arguments and returns the list of results in task order:
    run_xxx(fn, tasks, n) -> list
where `tasks` is a list of tuples of ints and `fn(*task)` does one unit of work.

The process runner uses spawn on every platform. The async runner takes an
async workload function and limits the number of tasks in flight.
"""
from __future__ import annotations

import asyncio
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor


def run_sequential(fn, tasks, n=1):
    return [fn(*t) for t in tasks]


def run_threads(fn, tasks, n):
    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(lambda t: fn(*t), tasks))


def run_processes(fn, tasks, n):
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n, mp_context=context) as ex:
        futures = [ex.submit(fn, *task) for task in tasks]
        return [future.result() for future in futures]


async def run_async(afn, tasks, n):
    """Run `afn(*task)` coroutines with at most n in flight. Return results in task order."""
    if n < 1:
        raise ValueError("n must be at least 1")
    limit = asyncio.Semaphore(n)

    async def run_one(task):
        async with limit:
            return await afn(*task)

    async with asyncio.TaskGroup() as group:
        futures = [group.create_task(run_one(task)) for task in tasks]
    return [future.result() for future in futures]


RUNNERS = {"sequential": run_sequential, "threads": run_threads, "processes": run_processes}

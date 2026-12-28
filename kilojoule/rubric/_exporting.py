"""Exporting many students' notebooks to PDF, several at once

:func:`kilojoule.export.export_pdf` works in the notebook's folder, which
is the whole process's working folder, so two can't run in one process.
:func:`export_all` keeps a few Python processes, which each take one
export after another (starting Python and importing kiloJoule for each
would take seconds).
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import warnings
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Tuple

#: the most exports run at once when nobody says how many
MOST = 6


@dataclass
class Export:
    """A student's notebook to export with their hand work

    :ivar label: who and what, ``"Doe, Jane, P1"``, for its warnings
    :ivar copy: for a numbered copy, ``(number, name, problem)``: the
        name is replaced by the number in what's exported
    """

    label: str
    notebook: Path
    output: Path
    handwork: Optional[Path] = None
    engine: Optional[str] = None
    copy: Optional[Tuple[str, str, str]] = None


def default_jobs() -> int:
    """How many exports to run at once: one for every two of the
    computer's processors, up to :data:`MOST`, so it can still be used"""
    return min(MOST, max(1, (os.cpu_count() or 2) // 2))


def export_all(items: List[Export], jobs: Optional[int] = None) -> Iterator[Tuple[str, int, List[str], bool]]:
    """Export each of `items`, up to `jobs` at once

    One that fails while others run is tried once more by itself at the
    end: LaTeX may have been installing a package for another.

    :param jobs: how many at once (default: :func:`default_jobs`)
    :returns: as they happen, ``("begun", i, [], False)`` and ``("done",
        i, warnings, whether it was exported)``
    :raises ValueError: if `jobs` is less than 1
    """
    if jobs is not None and jobs < 1:
        raise ValueError(f"jobs={jobs}: how many to export at once, 1 or more")
    jobs = min(jobs or default_jobs(), len(items))
    if jobs <= 1:
        for i, item in enumerate(items):
            yield "begun", i, [], False
            yield "done", i, *_result(item, *_export(item, _in_this_process))
        return
    failed = []
    for event, i, said, error in _together(items, jobs):
        if error:
            failed.append(i)
        else:
            yield event, i, said, event == "done"
    if failed:
        for event, n, said, error in _together([items[i] for i in failed], 1):
            if event == "done":
                yield "done", failed[n], *_result(items[failed[n]], said, error)


def _result(item: Export, said: List[str], error: str) -> Tuple[List[str], bool]:
    return said + ([f"{item.label}: not exported: {error}"] if error else []), not error


def _together(items: List[Export], jobs: int):
    """:func:`export_all` with `jobs` processes: ``("begun" or "done", i,
    warnings, error)``"""
    waiting, events = deque(range(len(items))), queue.SimpleQueue()
    workers = [_Worker() for _ in range(jobs)]
    # two students may have handed in one notebook: its exports share the names of their files
    turns = {os.path.normcase(os.path.abspath(e.notebook)): threading.Lock() for e in items}

    def work(worker):
        while True:
            try:
                i = waiting.popleft()
            except IndexError:
                return
            item = items[i]
            with turns[os.path.normcase(os.path.abspath(item.notebook))]:
                events.put(("begun", i, [], ""))
                try:
                    said, error = _export(item, worker.export)
                except Exception as e:  # the others go on
                    said, error = [], f"{type(e).__name__}: {e}"
            events.put(("done", i, said, error))

    threads = [threading.Thread(target=work, args=(w,), daemon=True) for w in workers]
    left = len(items)
    try:
        for thread in threads:
            thread.start()
        while left:
            try:
                event = events.get(timeout=0.5)  # Windows sees Ctrl+C only between waits
            except queue.Empty:
                continue
            left -= event[0] == "done"
            yield event
    except BaseException:
        waiting.clear()
        for worker in workers:
            worker.stopped = True
        for worker in workers:
            worker.stop()
        for thread in threads:  # each removes its nameless copy
            thread.join(5)
        raise
    for worker in workers:
        worker.close()


def _export(item: Export, call: Callable[..., Tuple[List[str], str]]) -> Tuple[List[str], str]:
    """``(warnings, error)`` of one export by `call`"""
    source, said, temporary = item.notebook, [], None
    try:
        if item.copy is not None:
            from ._packets import _anonymous_copy

            number, name, problem = item.copy
            try:
                temporary, left = _anonymous_copy(item.notebook, number, name, problem)
            except (OSError, ValueError) as e:
                return [], str(e)
            source = temporary
            said += [f"{item.label}: the notebook {w}" for w in left]
        shown, error = call(filename=str(source), output=str(item.output), engine=item.engine,
                            handwork=None if item.handwork is None else str(item.handwork))
        return said + [f"{item.label}: {w}" for w in shown], error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _in_this_process(**options) -> Tuple[List[str], str]:
    """Export here: ``(warnings about the hand work, error)``"""
    from ..export import export_pdf

    error = ""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            export_pdf(**options)
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as e:
            error = str(e) or type(e).__name__
    return [str(w.message) for w in caught if "handwork" in str(w.message)], error


class _Worker:
    """A Python process that exports what it's asked to, one at a time"""

    def __init__(self):
        self.process = None
        self.stopped = False

    def _start(self):
        # with this process's own path, so it's the same kiloJoule; not the working folder, which may be the
        # students' (-P)
        start = f"import sys; sys.path[:] = {[p for p in sys.path if p]!r}; from {__name__} import serve; serve()"
        self.process = subprocess.Popen([sys.executable, "-P", "-c", start], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def export(self, **options) -> Tuple[List[str], str]:
        if self.stopped:
            return [], "stopped"
        if self.process is None:
            self._start()
        paths = {k: v and os.path.abspath(v) for k, v in options.items() if k != "engine"}
        try:
            self.process.stdin.write(json.dumps({**options, **paths}).encode() + b"\n")
            self.process.stdin.flush()
            answer = self.process.stdout.readline()
        except OSError:
            answer = b""
        if not answer:  # the next has a new one; this one may not have ended quite yet
            self.process.kill()
            self.process.wait()
            self.process = None
            return [], "the program exporting it stopped"
        said, error = json.loads(answer)
        return said, error

    def close(self):
        """Let it end: nothing more is asked of it"""
        if self.process is not None:
            self.process.stdin.close()
            self.process.wait()
            self.process.stdout.close()

    def stop(self):
        """End it now. Ctrl+C reaches it too, and it then clears away the
        files it was working on, so it's given a moment for that"""
        process = self.process  # its thread may be giving it up just now
        if process is not None:
            try:
                process.wait(3)
            except subprocess.TimeoutExpired:
                process.kill()


def serve() -> None:
    """A worker process: read exports as JSON lines, and answer each with
    its warnings and error, until there are no more"""
    # what an export prints, and the programs it runs, mustn't get into the answers
    answers = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    asked = os.fdopen(os.dup(0), "rb")
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    for line in asked:
        try:
            answer = _in_this_process(**json.loads(line))
        except Exception as e:
            answer = [], f"{type(e).__name__}: {e}"
        answers.write(json.dumps(answer).encode() + b"\n")

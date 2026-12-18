"""A job asked to stop before it finished.

Nothing running can be interrupted from outside: the worker is inside torch's
`generate()` or ffmpeg's re-encode, and neither takes instructions. So a job is *asked*
and the work checks at the points it already has — between two parts of a long
recording, between two cues of a translation, before a child process starts.

What that is worth is the memory: 9 GB of STT weights on a 12 GB card, and the
translator's model, belong to a job that stopped caring about the answer.
"""

from __future__ import annotations

import threading


class Cancelled(Exception):
    """The job was asked to stop, and a checkpoint noticed."""


class Asked:
    """One job's cancel flag: `ask()` from the API, `check()` from the work.

    It is also the predicate the media calls take, because a child process is the one
    thing here that can be stopped outright: `cancel()` is what kills ffmpeg rather
    than letting it re-encode a 2 h movie for nobody.
    """

    def __init__(self) -> None:
        self._event = threading.Event()

    def ask(self) -> None:
        self._event.set()

    def __call__(self) -> bool:
        return self._event.is_set()

    def check(self, where: str) -> None:
        """Stop here if the job was asked to, naming what was in hand."""
        if self._event.is_set():
            raise Cancelled(f"cancelled {where}")

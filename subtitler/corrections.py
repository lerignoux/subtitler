"""The transcript rewritten before it becomes a subtitle file.

A recogniser hears what the speaker said, and two things it gives back are not the
recording: the hesitations it faithfully transcribes ("uh", "uh, sure"), and the names it
mishears because nobody told them ("LuoHeng" for a colleague called Laurent). A
Correction is where either is fixed: a find/replace pair run over every Cue's text,
before the translation and before the files are written, so the SRT, the burned-in copy
and the translated cues all say the same thing.

The rules are a small JSON document, not code, because the person who knows that the
speaker says "uh" forty times an hour is not the person who writes the pipeline. The copy
that ships in the image is `corrections.json` beside this file; a browser edits its own
copy, keeps it in localStorage, and hands it to each job as `corrections=`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .transcribe import Segment

#: The rules that ship with the image: the recogniser's habits, not anyone's names.
DEFAULT_FILE = Path(__file__).with_name("corrections.json")

#: A job carries its rules as text, and an HTTP form field is not where a novel goes.
MAX_CORRECTIONS_BYTES = 16_384
MAX_RULES = 100


@dataclass
class Rule:
    """One find/replace over a Cue's text.

    Literal unless `regex`, because the pattern the operator writes for "uh" is not the
    pattern they mean for a name: a literal never escapes, never backtracks, and says
    what it does. `replace` may use `$1` groups only when `regex` is set.
    """

    find: str
    replace: str
    regex: bool = False
    note: str = ""
    _re: re.Pattern | None = field(default=None, repr=False, compare=False)

    def sub(self, text: str) -> str:
        if self._re is not None:
            return self._re.sub(self.replace, text)
        return text.replace(self.find, self.replace)


def _groups(replacement: str) -> str:
    r"""`$1` becomes `\1`: the rules are edited in a browser, where a replacement writes
    `$1`, and run here, where it writes `\1`. Both are accepted, because the person
    fixing a transcript has no reason to know which language the rules end up in.
    """
    return re.sub(r"\$(\d)", r"\\\1", replacement)


def default_text() -> str:
    """The rules the image ships, as text: what the page's editor starts with, and what
    a job that says nothing about corrections gets."""
    return DEFAULT_FILE.read_text(encoding="utf-8")


def default_rules() -> list[Rule]:
    return parse(default_text())


def parse(text: str) -> list[Rule]:
    """The JSON into rules, naming which rule is wrong when one is.

    Every error is a ValueError the API answers as a 400 before the job starts: an hour
    of transcription is a cruel place to find out about a missing bracket.
    """
    if len(text.encode()) > MAX_CORRECTIONS_BYTES:
        raise ValueError(
            f"corrections are {len(text.encode())} bytes, over {MAX_CORRECTIONS_BYTES}: "
            f"this is a list of rules, not a text file"
        )
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"corrections are not JSON: {e}") from e

    rules = doc.get("rules") if isinstance(doc, dict) else doc
    if not isinstance(rules, list):
        raise ValueError('corrections are a JSON list of {"find", "replace"} objects, '
                         'or an object with a "rules" list')
    if len(rules) > MAX_RULES:
        raise ValueError(f"{len(rules)} rules is more than {MAX_RULES}: these run over "
                         "every cue of a movie")

    out: list[Rule] = []
    for i, raw in enumerate(rules):
        if not isinstance(raw, dict):
            raise ValueError(f"rule {i + 1} is an object with find/replace, not {raw!r}")
        unknown = set(raw) - {"find", "replace", "regex", "note"}
        if unknown:
            raise ValueError(f"rule {i + 1} has {sorted(unknown)}: it takes "
                             "find, replace, regex, note")
        find = raw.get("find")
        replace = raw.get("replace", "")
        regex = bool(raw.get("regex", False))
        if not isinstance(find, str) or not find:
            raise ValueError(f"rule {i + 1}: find is the text to look for, and it is "
                             f"not allowed to be empty ({find!r})")
        if not isinstance(replace, str):
            raise ValueError(f"rule {i + 1}: replace is a string, not {replace!r}")
        compiled = None
        if regex:
            try:
                compiled = re.compile(find)
            except re.error as e:
                raise ValueError(f"rule {i + 1} ({find!r}): not a valid regex: {e}") from e
            replace = _groups(replace)
        out.append(Rule(find=find, replace=replace, regex=regex,
                        note=str(raw.get("note", "")), _re=compiled))
    return out


def apply(segments: list[Segment], rules: list[Rule]) -> tuple[list[Segment], dict]:
    """The rules over every cue, in order, with the cues that the rules emptied out.

    Returns the cues and what the pass was worth telling: a cue left with nothing but a
    hesitation is gone rather than kept as an empty subtitle, and `dropped` is how the
    job says so out loud.
    """
    stats = {"changed": 0, "dropped": 0}
    if not rules:
        return segments, stats
    out: list[Segment] = []
    for seg in segments:
        text = seg.text
        for rule in rules:
            text = rule.sub(text)
        if text == seg.text:
            out.append(seg)
            continue
        stats["changed"] += 1
        text = text.strip()
        if not text:
            stats["dropped"] += 1
            continue
        out.append(Segment(seg.start, seg.end, text))
    return out, stats

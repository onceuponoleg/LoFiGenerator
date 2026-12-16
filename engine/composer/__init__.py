from __future__ import annotations

from .engine import compose
from .models import Composition, DrumEvent, NoteEvent, SectionBlock
from .moods import CHORD_INTERVALS, MOOD_CONFIG, NOTE_NAMES

__all__ = [
    "CHORD_INTERVALS",
    "MOOD_CONFIG",
    "NOTE_NAMES",
    "Composition",
    "DrumEvent",
    "NoteEvent",
    "SectionBlock",
    "compose",
]

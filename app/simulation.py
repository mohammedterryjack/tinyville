"""Tinyville Simulation Engine — Jetson-adapted port of Stanford Smallville.

Derived from Park et al. (2023) Generative Agents (Apache-2.0).
Residents wait for structured LLM results for decisions, conversations, plans,
destinations, RSVPs, poignancy and reflections. The simulation clock slows or
holds while the model works; the web UI remains responsive.
"""
from __future__ import annotations

import json
import os
import queue
import random
import re
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .embeddings import LocalEmbedder
from .llm import (
    build_llm,
    CONVERSATION_SCHEMA,
    DECIDE_TO_TALK_SCHEMA,
    INTENT_SCHEMA,
    INTERVIEW_SCHEMA,
    REFLECTION_SCHEMA,
    SYSTEM_PREFIX,
    LocalLLMClient,
    conversation_schema,
    daily_plan_batch_schema,
    replan_schema,
    PLAN_BLOCK_LIMIT,
    decide_to_talk_grammar,
    destination_batch_schema,
    utterance_schema,
    poignancy_batch_schema,
    rsvp_batch_schema,
)
from .maze import Maze, Tile
from .memory import MemoryStream
from .social import EscalationScorer, LineBank, Relationships, central_memories, fill_slots, keywords

START_DT = datetime(2023, 2, 13, 8, 15)  # Monday Feb 13, 2023 08:15 (Smallville day 1)
PARTY_DAY = 1  # Tuesday Feb 14
PARTY_START = 17 * 60
PARTY_END = 19 * 60

PUBLIC_HUBS = [
    "Hobbs Cafe",
    "Johnson Park",
    "The Rose and Crown Pub",
    "Oak Hill College",
    "The Willows Market and Pharmacy",
    "Harvey Oak Supply Store",
]

HOME = "@home"
PARTY_FACT = "Isabella Rodriguez is hosting a Valentine's Day party at Hobbs Cafe on Tuesday Feb 14 from 5pm to 7pm"
MAYOR_FACT = "Sam Moore is running for mayor in the upcoming local election"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except Exception:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except Exception:
        return default


# ---------------------------------------------------------------------------
# Persona-seeded daily schedule templates (code, no LLM).
# Each entry: (start "HH:MM", sector or HOME, activity, emoji)
# ---------------------------------------------------------------------------
def _sched(*rows: Tuple[str, str, str, str]) -> List[Tuple[str, str, str, str]]:
    return list(rows)


SCHEDULES: Dict[str, List[Tuple[str, str, str, str]]] = {
    "Isabella Rodriguez": _sched(
        ("06:00", HOME, "getting ready for the day", "🍳"),
        ("07:30", "Hobbs Cafe", "opening Hobbs Cafe", "☕"),
        ("08:00", "Hobbs Cafe", "serving morning coffee at the counter", "☕"),
        ("12:00", "Hobbs Cafe", "serving lunch and inviting customers to the Valentine's party", "🎉"),
        ("15:00", "Hobbs Cafe", "preparing Hobbs Cafe for the Valentine's party", "🎉"),
        ("17:00", "Hobbs Cafe", "serving afternoon customers", "☕"),
        ("20:00", HOME, "closing up and heading home", "🏠"),
        ("23:00", HOME, "sleeping", "😴"),
    ),
    "Arthur Burton": _sched(
        ("07:00", HOME, "having breakfast at home", "🍳"),
        ("09:30", "Hobbs Cafe", "having morning coffee at Hobbs Cafe", "☕"),
        ("11:00", HOME, "practising new cocktail recipes at home", "🍸"),
        ("13:00", HOME, "having lunch at home", "🍽️"),
        ("15:00", "The Rose and Crown Pub", "preparing the bar before opening", "🍺"),
        ("17:00", "The Rose and Crown Pub", "tending the bar at The Rose and Crown Pub", "🍺"),
        ("22:00", HOME, "closing the pub and heading home", "🏠"),
        ("23:59", HOME, "sleeping", "😴"),
    ),
    "Maria Lopez": _sched(
        ("10:00", HOME, "waking up and having breakfast", "🍳"),
        ("11:00", "Oak Hill College", "studying physics at Oak Hill College", "📚"),
        ("13:00", "Hobbs Cafe", "having lunch and studying at Hobbs Cafe", "☕"),
        ("15:00", HOME, "streaming games on Twitch", "🎮"),
        ("19:00", HOME, "having dinner and gaming", "🎮"),
        ("23:59", HOME, "sleeping", "😴"),
    ),
    "Klaus Mueller": _sched(
        ("07:00", HOME, "getting ready for the day", "🍳"),
        ("08:00", "Oak Hill College", "writing his research paper in the library", "📚"),
        ("12:00", "Hobbs Cafe", "having lunch at Hobbs Cafe", "🍽️"),
        ("13:30", "Oak Hill College", "researching gentrification in the library", "📚"),
        ("18:00", HOME, "having dinner at the dorm", "🍽️"),
        ("20:00", HOME, "reading sociology papers", "📖"),
        ("23:00", HOME, "sleeping", "😴"),
    ),
    "Ryan Park": _sched(
        ("09:00", HOME, "waking up and having coffee", "☕"),
        ("10:00", HOME, "coding his new mobile app", "💻"),
        ("12:30", "Hobbs Cafe", "having lunch at Hobbs Cafe", "🍽️"),
        ("14:00", HOME, "coding and reading about new technology", "💻"),
        ("18:30", "The Rose and Crown Pub", "having dinner at The Rose and Crown Pub", "🍺"),
        ("21:00", HOME, "relaxing at home", "🛋️"),
        ("23:59", HOME, "sleeping", "😴"),
    ),
    "Sam Moore": _sched(
        ("05:00", HOME, "waking up early", "🌅"),
        ("06:00", "Johnson Park", "taking a morning walk around Johnson Park", "🌳"),
        ("08:00", "Hobbs Cafe", "reading and chatting at Hobbs Cafe", "📖"),
        ("11:00", "Johnson Park", "tending the park and talking to neighbours about his mayoral run", "🌳"),
        ("13:00", HOME, "having lunch at home", "🍽️"),
        ("15:00", "Johnson Park", "walking around Johnson Park", "🌳"),
        ("17:30", HOME, "reading at home", "📖"),
        ("21:00", HOME, "sleeping", "😴"),
    ),
    "John Lin": _sched(
        ("06:00", HOME, "having breakfast with his family", "🍳"),
        ("08:30", "The Willows Market and Pharmacy", "opening the pharmacy counter", "💊"),
        ("09:00", "The Willows Market and Pharmacy", "helping customers at the pharmacy counter", "💊"),
        ("13:00", "The Willows Market and Pharmacy", "having lunch behind the pharmacy counter", "🥪"),
        ("17:00", HOME, "heading home from the pharmacy", "🏠"),
        ("18:30", HOME, "having dinner with Mei and Eddy", "🍽️"),
        ("22:00", HOME, "sleeping", "😴"),
    ),
    "Mei Lin": _sched(
        ("07:00", HOME, "getting the family ready", "🍳"),
        ("09:30", "Oak Hill College", "preparing her philosophy lecture", "📚"),
        ("10:00", "Oak Hill College", "teaching philosophy at Oak Hill College", "📚"),
        ("14:00", HOME, "working on her research paper at home", "📝"),
        ("18:00", HOME, "making dinner for the family", "🍽️"),
        ("22:00", HOME, "sleeping", "😴"),
    ),
    "Eddy Lin": _sched(
        ("07:30", HOME, "having breakfast", "🍳"),
        ("09:30", "Oak Hill College", "attending music theory classes", "🎵"),
        ("13:00", "Hobbs Cafe", "eating and studying music at Hobbs Cafe", "🎵"),
        ("16:00", HOME, "working on his composition project", "🎵"),
        ("19:00", HOME, "having dinner with his family", "🍽️"),
        ("23:00", HOME, "sleeping", "😴"),
    ),
    "Tom Moreno": _sched(
        ("06:30", HOME, "having breakfast with Jane", "🍳"),
        ("07:45", "The Willows Market and Pharmacy", "opening The Willows Market", "🛒"),
        ("08:00", "The Willows Market and Pharmacy", "helping customers at the grocery counter", "🛒"),
        ("13:00", "The Willows Market and Pharmacy", "having lunch at the store", "🥪"),
        ("18:00", HOME, "having dinner with Jane", "🍽️"),
        ("20:00", HOME, "relaxing at home", "🛋️"),
        ("22:30", HOME, "sleeping", "😴"),
    ),
    "Jane Moreno": _sched(
        ("07:00", HOME, "making breakfast for Tom", "🍳"),
        ("09:30", "The Willows Market and Pharmacy", "doing the grocery shopping", "🛒"),
        ("11:00", HOME, "tidying up the house", "🧹"),
        ("13:00", "Hobbs Cafe", "meeting friends for lunch at Hobbs Cafe", "☕"),
        ("15:00", "Johnson Park", "taking a walk in Johnson Park", "🌳"),
        ("17:00", HOME, "cooking dinner for Tom", "🍽️"),
        ("22:00", HOME, "sleeping", "😴"),
    ),
    "Carmen Ortiz": _sched(
        ("06:30", HOME, "getting ready for work", "🍳"),
        ("07:45", "Harvey Oak Supply Store", "opening Harvey Oak Supply Store", "🧰"),
        ("08:00", "Harvey Oak Supply Store", "helping customers at Harvey Oak Supply Store", "🧰"),
        ("13:00", "Harvey Oak Supply Store", "having lunch at the store", "🥪"),
        ("18:00", "The Rose and Crown Pub", "relaxing at The Rose and Crown Pub", "🍺"),
        ("20:00", HOME, "working on her online shop", "💻"),
        ("22:30", HOME, "sleeping", "😴"),
    ),
    "Tamara Taylor": _sched(
        ("06:00", HOME, "having breakfast", "🍳"),
        ("08:00", HOME, "writing her children's book", "✍️"),
        ("12:00", "Hobbs Cafe", "having lunch at Hobbs Cafe", "🍽️"),
        ("13:30", HOME, "drawing comics for her adult comic series", "🎨"),
        ("18:00", HOME, "having dinner with Carmen", "🍽️"),
        ("22:00", HOME, "sleeping", "😴"),
    ),
    "Wolfgang Schulz": _sched(
        ("05:00", HOME, "waking up for training", "🌅"),
        ("05:30", "Johnson Park", "going for a morning run in Johnson Park", "🏃"),
        ("07:00", HOME, "having breakfast", "🍳"),
        ("09:00", "Oak Hill College", "studying chemistry at Oak Hill College", "📚"),
        ("12:30", "Hobbs Cafe", "having lunch at Hobbs Cafe", "🍽️"),
        ("14:00", "Oak Hill College", "studying for his exams", "📚"),
        ("18:00", HOME, "exercising in his room", "🏋️"),
        ("21:00", HOME, "sleeping", "😴"),
    ),
    "Ayesha Khan": _sched(
        ("07:30", HOME, "having breakfast", "🍳"),
        ("10:00", "Oak Hill College", "taking literature classes at the library", "📚"),
        ("12:30", "Hobbs Cafe", "having lunch at Hobbs Cafe", "🍽️"),
        ("14:00", "Oak Hill College", "researching her Shakespeare thesis in the library", "📚"),
        ("18:00", HOME, "having dinner at the dorm", "🍽️"),
        ("20:00", HOME, "reading novels", "📖"),
        ("23:00", HOME, "sleeping", "😴"),
    ),
    "Abigail Chen": _sched(
        ("07:00", HOME, "having breakfast", "🍳"),
        ("09:00", HOME, "animating her client project", "🎨"),
        ("12:30", "Hobbs Cafe", "having lunch at Hobbs Cafe", "🍽️"),
        ("14:00", HOME, "experimenting with interactive art tools", "🎨"),
        ("18:30", "The Rose and Crown Pub", "meeting friends at The Rose and Crown Pub", "🍺"),
        ("22:00", HOME, "sleeping", "😴"),
    ),
    "Latoya Williams": _sched(
        ("06:00", HOME, "having breakfast", "🍳"),
        ("08:00", HOME, "editing her travel photography series", "📷"),
        ("12:00", "Johnson Park", "taking photos in Johnson Park", "📷"),
        ("13:30", "Hobbs Cafe", "having lunch at Hobbs Cafe", "🍽️"),
        ("15:00", HOME, "editing photos", "📷"),
        ("19:00", HOME, "having dinner with housemates", "🍽️"),
        ("22:00", HOME, "sleeping", "😴"),
    ),
    "Rajiv Patel": _sched(
        ("09:00", HOME, "having a slow breakfast", "🍳"),
        ("10:30", HOME, "painting for his first solo show", "🎨"),
        ("13:00", "Hobbs Cafe", "having lunch at Hobbs Cafe", "🍽️"),
        ("14:30", HOME, "painting in his room", "🎨"),
        ("18:00", HOME, "practising guitar", "🎸"),
        ("20:00", "The Rose and Crown Pub", "having a drink at The Rose and Crown Pub", "🍺"),
        ("23:30", HOME, "sleeping", "😴"),
    ),
    "Francisco Lopez": _sched(
        ("08:00", HOME, "having breakfast", "🍳"),
        ("10:00", HOME, "filming the co-living web series", "🎬"),
        ("13:00", "Hobbs Cafe", "having lunch at Hobbs Cafe", "🍽️"),
        ("15:00", "Oak Hill College", "attending an improv comedy class", "🎭"),
        ("18:00", HOME, "editing web series footage", "🎬"),
        ("20:30", "The Rose and Crown Pub", "hanging out at The Rose and Crown Pub", "🍺"),
        ("23:30", HOME, "sleeping", "😴"),
    ),
    "Hailey Johnson": _sched(
        ("07:00", HOME, "having breakfast", "🍳"),
        ("09:00", HOME, "writing her novel", "✍️"),
        ("12:00", "Hobbs Cafe", "having lunch and chatting with Isabella", "☕"),
        ("14:00", "Johnson Park", "looking for story ideas in Johnson Park", "🌳"),
        ("16:00", HOME, "planning her podcast", "🎙️"),
        ("19:00", HOME, "having dinner with housemates", "🍽️"),
        ("23:00", HOME, "sleeping", "😴"),
    ),
    "Adam Smith": _sched(
        ("07:00", HOME, "having breakfast", "🍳"),
        ("09:00", HOME, "writing his book on creativity", "✍️"),
        ("12:30", "Hobbs Cafe", "having lunch and debating ideas at Hobbs Cafe", "☕"),
        ("14:30", "Johnson Park", "thinking about philosophy in Johnson Park", "🌳"),
        ("17:00", HOME, "writing at home", "✍️"),
        ("19:00", "The Rose and Crown Pub", "discussing the local election at the pub", "🍺"),
        ("23:00", HOME, "sleeping", "😴"),
    ),
    "Carlos Gomez": _sched(
        ("08:00", HOME, "having breakfast", "🍳"),
        ("10:00", "Johnson Park", "writing poetry in Johnson Park", "🌳"),
        ("12:30", "Hobbs Cafe", "having lunch at Hobbs Cafe", "🍽️"),
        ("14:00", HOME, "working on his poetry collection", "✍️"),
        ("17:00", "Oak Hill College", "attending a creative writing workshop", "📚"),
        ("20:00", HOME, "reading poetry", "📖"),
        ("23:00", HOME, "sleeping", "😴"),
    ),
    "Giorgio Rossi": _sched(
        ("07:00", HOME, "having breakfast", "🍳"),
        ("09:00", HOME, "working on his maths research", "🔢"),
        ("12:30", "Hobbs Cafe", "having lunch at Hobbs Cafe", "🍽️"),
        ("14:00", "Oak Hill College", "attending maths classes", "📚"),
        ("17:30", HOME, "studying mathematical patterns", "🔢"),
        ("20:00", HOME, "reading", "📖"),
        ("23:00", HOME, "sleeping", "😴"),
    ),
    "Jennifer Moore": _sched(
        ("05:30", HOME, "waking up with Sam", "🌅"),
        ("07:00", HOME, "painting watercolours", "🎨"),
        ("11:00", "The Willows Market and Pharmacy", "buying art supplies and groceries", "🛒"),
        ("12:30", HOME, "having lunch at home", "🍽️"),
        ("14:00", HOME, "preparing for her exhibition", "🎨"),
        ("17:00", "Johnson Park", "walking with Sam in Johnson Park", "🌳"),
        ("19:00", HOME, "having dinner with Sam", "🍽️"),
        ("21:00", HOME, "sleeping", "😴"),
    ),
    "Yuriko Yamamoto": _sched(
        ("07:00", HOME, "having breakfast", "🍳"),
        ("09:00", HOME, "working on a tax compliance project", "💼"),
        ("12:30", "Hobbs Cafe", "having lunch at Hobbs Cafe", "🍽️"),
        ("14:00", HOME, "studying new tax laws", "📚"),
        ("18:00", "The Willows Market and Pharmacy", "picking up groceries", "🛒"),
        ("19:30", HOME, "having dinner at home", "🍽️"),
        ("23:00", HOME, "sleeping", "😴"),
    ),
}

DEFAULT_SCHEDULE = _sched(
    ("07:00", HOME, "having breakfast at home", "🍳"),
    ("09:30", "Hobbs Cafe", "having coffee at Hobbs Cafe", "☕"),
    ("11:00", HOME, "working on a personal project", "💼"),
    ("13:00", "Hobbs Cafe", "having lunch at Hobbs Cafe", "🍽️"),
    ("15:00", "Johnson Park", "taking a walk in Johnson Park", "🌳"),
    ("18:00", HOME, "having dinner at home", "🍽️"),
    ("20:00", HOME, "relaxing at home", "🛋️"),
    ("23:00", HOME, "sleeping", "😴"),
)


# v0.5.1: text quality checks. Model text saved to memories or spoken aloud must be
# English and a complete phrase; otherwise the output counts as invalid and is retried.
_ALLOWED_NON_ASCII = set("‘’“”–—…")
_DANGLING = {
    "a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "at", "for", "with", "by",
    "from", "as", "that", "which", "is", "are", "was", "were", "my", "your", "his", "her",
    "their", "our", "its", "this", "these", "those", "about", "into", "than", "if", "because",
}
_SHORT_OK = {"hi", "hello", "hey", "yes", "no", "ok", "okay", "sure", "thanks", "bye", "goodbye",
             "yeah", "yep", "nope", "maybe", "right", "exactly", "indeed", "welcome", "morning"}


def is_english(text: str) -> bool:
    return all(ord(c) < 128 or c in _ALLOWED_NON_ASCII for c in text)


def clean_model_text(text: Any) -> str:
    t = str(text or "").strip()
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", t).strip()


def is_fragment(text: str, min_words: int = 2) -> bool:
    """True if text looks cut off or is not a usable phrase."""
    t = text.strip()
    if not t or not any(c.isalnum() for c in t):
        return True
    if t.count('"') % 2 or t.count("(") != t.count(")"):
        return True
    if t[-1] in ",;:-/&(":
        return True
    words = re.findall(r"[A-Za-z']+", t)
    if not words:
        return True
    if words[-1].lower() in _DANGLING and t[-1] not in ".!?":
        return True
    if len(words) < min_words and not (len(words) == 1 and words[0].lower() in _SHORT_OK):
        return True
    # Leaked JSON or script punctuation from a broken generation.
    if re.search(r"[\[\]{}]|','|\"\s*:", t):
        return True
    return False


def clip_words(text: Any, limit: int) -> str:
    """Shorten text for a prompt at a word boundary, never in the middle of a word."""
    t = " ".join(str(text or "").split())
    if len(t) <= limit:
        return t
    cut = t[:limit]
    if t[limit] != " " and " " in cut:
        cut = cut[: cut.rfind(" ")]
    cut = cut.rstrip(" ,;:-")
    if cut.count('"') % 2:
        # Do not leave a quotation open: the model copied such cut-off quotes as speech.
        cut = cut[: cut.rfind('"')].rstrip(" ,;:-(/")
    return cut


_PLACEHOLDER_TEXT = {"none", "null", "n/a", "na", "nil", "nothing", "-", "stay", "unknown", "tbd"}


def placeholder_text(text: Any) -> bool:
    return clean_model_text(text).strip(" .!").lower() in _PLACEHOLDER_TEXT


def cut_at_limit(text: Any, limit: int) -> bool:
    """A string that reaches the grammar's character limit and stops mid-phrase was cut off."""
    t = clean_model_text(text)
    return len(t) >= limit - 1 and t[-1:] not in ".!?"


def norm_line(text: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", clean_model_text(text).lower()))


# Words that can naturally end a short spoken line that has no punctuation.
_LINE_END_OK = _SHORT_OK | {
    "too", "you", "me", "it", "so", "up", "on", "in", "out", "now", "go", "do", "am", "is",
    "why", "who", "how", "wow", "oh", "ah", "nice", "cool", "great", "fine", "good", "same",
    "later", "please", "there", "here", "what", "really", "true", "agreed", "done", "soon",
}


def good_text(text: Any, min_words: int = 2) -> bool:
    t = clean_model_text(text)
    return is_english(t) and not is_fragment(t, min_words)


# Narration or instructions leaking into a spoken line.
_META_LINE = re.compile(
    r"^(to start|let me start|i would say|sure,? here|to keep the conversation|to continue the conversation|"
    r"with a smile,? i say|i say,|the conversation|as an ai)"
    r"|\b(i could mention|i should say|the conversation so far)\b",
    re.I,
)


def _hm(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def role_summary(learned: str, name: str) -> str:
    txt = learned.replace(name, "").strip()
    txt = re.sub(r"^(is|was)\s+(a|an|the)?\s*", "", txt)
    txt = txt.split(" who ")[0].split(".")[0].split(",")[0]
    return txt.strip()[:60] or "resident"


@dataclass
class PlanBlock:
    start_min: int
    sector: str
    activity: str
    emoji: str
    source: str = "template"  # "template" | "invite"
    arena: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        h, m = divmod(self.start_min % 1440, 60)
        return {
            "time": f"{h:02d}:{m:02d}",
            "start_min": self.start_min,
            "sector": self.sector,
            "activity": self.activity,
            "emoji": self.emoji,
            "source": self.source,
        }


@dataclass
class ActiveConversation:
    conv_id: int
    participants: Tuple[str, str]
    sector: str
    started_min: int
    turns: List[Dict[str, str]]
    summary: str
    kind: str  # "smalltalk" | "news"
    source: str  # "template" | "llm"
    llm_state: str  # "none" | "queued" | "done" | "dropped"
    end_min: int
    topics: List[str] = field(default_factory=list)
    realtime: bool = False
    requested_at: float = 0.0
    play_at: float = 0.0
    line_s: float = 2.5
    llm_kind: str = ""  # "news" | "smalltalk": which prompt the LLM job used
    prefetched: bool = False
    llm_started: bool = False  # the LLM job for this conversation has begun running
    # v0.5.1 iterative dialogue (Stanford agent_chat_v2 / iterative_convo).
    llm_turns: List[Dict[str, str]] = field(default_factory=list)
    llm_first: str = ""
    llm_meta: Dict[str, Any] = field(default_factory=dict)
    llm_chosen_topic: str = ""

    def current_turn(self, sim_min: int) -> Optional[Dict[str, str]]:
        if not self.turns:
            return None
        if self.realtime:
            now = time.monotonic()
            if self.llm_state == "queued":
                # Open immediately with the teller's first line, then show that
                # the listener is waiting. The news is already stored.
                if now - self.requested_at < self.line_s:
                    return self.turns[0]
                listener = self.turns[1]["speaker"] if len(self.turns) > 1 else self.participants[1]
                return {"speaker": listener, "text": "…"}
            idx = min(len(self.turns) - 1, max(0, int((now - self.play_at) / self.line_s)))
            return self.turns[idx]
        elapsed = max(0, sim_min - self.started_min)
        idx = min(len(self.turns) - 1, elapsed // 3)
        return self.turns[idx]

    def to_dict(self, sim_min: int) -> Dict[str, Any]:
        return {
            "id": self.conv_id,
            "participants": list(self.participants),
            "sector": self.sector,
            "started_min": self.started_min,
            "turns": self.turns,
            "current_turn": self.current_turn(sim_min),
            "summary": self.summary,
            "kind": self.kind,
            "source": self.source,
            "llm_state": self.llm_state,
            "waiting": self.realtime and self.llm_state == "queued",
        }


@dataclass
class Prefetch:
    """An LLM conversation prepared before two residents have actually met."""
    pair: Tuple[str, str]
    kind: str  # "news" | "smalltalk"
    topics: List[str]
    first: str  # speaker of the first line
    second: str
    created_min: int
    requested_at: float
    day_idx: int
    state: str = "queued"  # "queued" | "ready" | "failed"
    turns: Optional[List[Dict[str, str]]] = None
    ready_at: float = 0.0
    started: bool = False
    conv_id: Optional[int] = None  # set once a live conversation adopted it


class Agent:
    def __init__(self, spec: Dict[str, Any], maze: Maze, embedder: LocalEmbedder, rng: random.Random):
        self.name: str = spec["name"]
        self.first_name: str = spec["first_name"]
        self.age: int = int(spec["age"])
        self.innate: str = spec["innate"]
        self.learned: str = spec["learned"]
        self.currently: str = spec["currently"]
        self.lifestyle: str = spec["lifestyle"]
        self.living_area: str = spec["living_area"]
        self.sprite: str = spec["sprite"]
        self.role = role_summary(self.learned, self.name)

        parts = self.living_area.split(":")
        self.home_sector = maze.resolve_sector(parts[1] if len(parts) > 1 else self.name)
        self.home_arena = parts[2] if len(parts) > 2 else None

        sx, sy = spec["start_tile"]
        if not maze.is_walkable(sx, sy):
            sx, sy = maze.pick_tile(self.home_sector, self.home_arena, rng=rng)
        self.tile: Tile = (sx, sy)
        self.facing: str = "down"
        self.path: List[Tile] = []

        mem_cap = _env_int("MEMORY_MAX_NODES", 120)
        self.memory = MemoryStream(embedder, max_nodes=mem_cap)
        if self.currently:
            self.memory.add(self.currently, kind="event", sim_min=0, importance=8)
        for m in spec.get("initial_memories", []):
            self.memory.add(m, kind="event", sim_min=0)

        # Explicit knowledge of the two Smallville storylines (code, not keyword guessing)
        blob = " ".join([self.currently] + list(spec.get("initial_memories", []))).lower()
        self.knows_party = "valentine" in blob and "party" in blob
        self.knows_mayor = "sam" in blob and "running" in blob and "mayor" in blob
        self.party_invited_by: Optional[str] = "self" if self.knows_party else None
        self.party_rsvp: str = "attend" if self.name == "Isabella Rodriguez" else "none"
        self.mayor_heard_from: Optional[str] = "self" if self.knows_mayor else None

        self.plan_day: int = -1
        self.daily_plan: List[PlanBlock] = []
        self.block_idx: int = 0
        self.block: Optional[PlanBlock] = None
        self.target_tile: Optional[Tile] = None
        self.arrived: bool = False
        self.last_repath_min: int = -999

        self.current_activity: str = "starting the day"
        self.current_emoji: str = "☀️"
        self.current_sector: str = maze.tile_info(self.tile[0], self.tile[1])["sector"] or self.home_sector

        self.chat_partner: Optional[str] = None
        self.active_conv_id: Optional[int] = None
        self.pair_last_chat: Dict[str, int] = {}
        self.met: Set[str] = set()
        self.llm_conv_days: Dict[int, int] = {}
        self.llm_pair_days: Dict[Tuple[str, int], int] = {}

        self.intent: str = ""
        self.intent_day: int = -1
        self.intent_requested_day: int = -1
        self.reflected_day: int = -1
        self.midday_reflected_day: int = -1
        self.dest_routed_blocks: Set[Tuple[int, int]] = set()
        self.rsvp_requested_day: int = -1

        self.asleep: bool = False
        self.wait_jobs: Dict[int, str] = {}
        self.dest_waiting: Optional[PlanBlock] = None
        self.rsvp_failsafe: bool = False
        self.party_planned: bool = False
        self.replan_pending: bool = False
        self.replans_today: int = 0
        self.replan_day: int = -1

    @property
    def attending_party(self) -> bool:
        """The party is in this resident's own plan for the party day (or the host)."""
        return self.name == "Isabella Rodriguez" or self.party_planned

    def plan_has_party(self) -> bool:
        plan = self.daily_plan
        for i, b in enumerate(plan):
            end = plan[i + 1].start_min if i + 1 < len(plan) else 24 * 60
            if b.sector == "Hobbs Cafe" and b.start_min < PARTY_END and end > PARTY_START:
                return True
            if re.search(r"valentine|\bparty\b", b.activity.lower()) and PARTY_START - 60 <= b.start_min < PARTY_END:
                return True
        return False

    def build_schedule(
        self,
        day_idx: int,
        maze: Maze,
        jitter_rng: Optional[random.Random] = None,
        jitter_min: int = 0,
    ) -> List[PlanBlock]:
        rows = SCHEDULES.get(self.name, DEFAULT_SCHEDULE)
        blocks: List[PlanBlock] = []
        for idx, (t, sec, act, emo) in enumerate(rows):
            start_m = _hm(t)
            if jitter_rng is not None and jitter_min > 0 and idx > 0 and start_m >= 6 * 60 and start_m <= 21 * 60:
                delta = jitter_rng.randint(-jitter_min, jitter_min)
                start_m = max(60, min(23 * 60 + 30, start_m + delta))
            sector = self.home_sector if sec == HOME else maze.resolve_sector(sec)
            arena = self.home_arena if sec == HOME else None
            blocks.append(PlanBlock(start_m, sector, act, emo, "template", arena))
        if day_idx == PARTY_DAY and self.name == "Isabella Rodriguez":
            blocks = [b for b in blocks if not (PARTY_START <= b.start_min < PARTY_END)]
            blocks.append(PlanBlock(PARTY_START, "Hobbs Cafe", "hosting the Valentine's Day party!", "🎉", "invite"))
            blocks.append(PlanBlock(PARTY_END, "Hobbs Cafe", "tidying up after the party", "☕"))
        # v0.5.2: guests are not put at the party by an RSVP. Going there comes from
        # the resident's own LLM plan, which sees the memories it has about the party.
        blocks.sort(key=lambda b: b.start_min)
        return blocks

    def remove_party_from_plan(self) -> None:
        if self.name == "Isabella Rodriguez":
            return
        if any(b.source == "invite" for b in self.daily_plan):
            self.daily_plan = [b for b in self.daily_plan if b.source != "invite"]
            self.block_idx = -1

    def apply_wake_hour(self, wake_hour: int) -> None:
        if wake_hour not in (6, 7, 8, 9) or len(self.daily_plan) < 2:
            return
        target_min = wake_hour * 60
        for b in self.daily_plan:
            if b.start_min >= 5 * 60 and b.start_min <= 10 * 60 and b.activity != "sleeping":
                b.start_min = target_min
                break
        self.daily_plan.sort(key=lambda b: b.start_min)
        self.block_idx = -1

    def apply_plan_blocks(
        self,
        blocks: List[Dict[str, Any]],
        maze: Maze,
        not_before: int = 0,
        source: str = "llm_plan",
    ) -> int:
        """Put the LLM's plan blocks into the day.

        Each block runs from its hour until the next block the model gave (at most
        two hours). The routine resumes afterwards unless the next routine entry
        starts sooner. Blocks that already started are left alone.
        """
        items = []
        for item in blocks or []:
            if not isinstance(item, dict):
                continue
            hour = item.get("hour")
            sector_name = str(item.get("sector") or "").strip()
            act = clean_model_text(item.get("activity"))
            if not isinstance(hour, int) or not sector_name or sector_name == "none":
                continue
            if not act or placeholder_text(act):
                continue
            start_m = max(6 * 60, min(21 * 60, hour * 60))
            if start_m < not_before:
                continue
            items.append((start_m, sector_name, act))
        if not items:
            return 0
        items.sort(key=lambda x: x[0])
        dedup: List[Tuple[int, str, str]] = []
        for it in items:
            if dedup and dedup[-1][0] == it[0]:
                dedup[-1] = it
            else:
                dedup.append(it)
        routine = list(self.daily_plan)
        applied = 0
        for k, (start_m, sector_name, act) in enumerate(dedup):
            nxt = dedup[k + 1][0] if k + 1 < len(dedup) else None
            end_m = min(22 * 60 + 30, start_m + 120)
            if nxt is not None:
                end_m = min(end_m, nxt)
            sector = self.home_sector if sector_name == HOME else maze.resolve_sector(sector_name)
            arena = self.home_arena if sector_name == HOME else None
            before = [b for b in routine if b.start_min <= start_m]
            resume = before[-1] if before else routine[0]
            kept = [b for b in self.daily_plan if not (start_m <= b.start_min < end_m and b.activity != "sleeping")]
            kept.append(PlanBlock(start_m, sector, act[:PLAN_BLOCK_LIMIT + 10], "✨" if source == "llm_plan" else "🧭", source, arena))
            if end_m < 22 * 60 + 30 and not any(b.start_min == end_m for b in kept) and (nxt is None):
                later = [b for b in routine if start_m < b.start_min <= end_m]
                if later:
                    pass  # the routine's own next entry follows
                else:
                    kept.append(PlanBlock(end_m, resume.sector, resume.activity, resume.emoji, resume.source, resume.arena))
            elif end_m < 22 * 60 + 30 and nxt is None and not any(b.start_min == end_m for b in kept):
                kept.append(PlanBlock(end_m, resume.sector, resume.activity, resume.emoji, resume.source, resume.arena))
            kept.sort(key=lambda b: b.start_min)
            self.daily_plan = kept
            applied += 1
        self.block_idx = -1
        return applied

    def replan_after_chat(self, sector_name: str, activity: str, mod: int, maze: Maze) -> None:
        if not sector_name or sector_name == "stay":
            return
        sector = self.home_sector if sector_name == HOME else maze.resolve_sector(sector_name)
        arena = self.home_arena if sector_name == HOME else None
        start_m = max(6 * 60, min(21 * 60 + 30, mod + 2))
        end_m = min(22 * 60 + 30, start_m + 90)
        act = (activity or f"heading to {sector}").strip()[:70]
        kept = [b for b in self.daily_plan if not (start_m <= b.start_min < end_m and b.source != "invite")]
        before = [b for b in kept if b.start_min < start_m]
        resume = before[-1] if before else kept[0]
        kept.append(PlanBlock(start_m, sector, act, "🧭", "llm_replan", arena))
        if not any(b.start_min == end_m for b in kept):
            kept.append(PlanBlock(end_m, resume.sector, resume.activity, resume.emoji, resume.source, resume.arena))
        kept.sort(key=lambda b: b.start_min)
        self.daily_plan = kept
        self.block_idx = -1

    def _insert_party(self, blocks: List[PlanBlock]) -> List[PlanBlock]:
        if any(b.source == "invite" for b in blocks):
            return blocks
        kept = [b for b in blocks if not (PARTY_START <= b.start_min < PARTY_END)]
        before = [b for b in kept if b.start_min < PARTY_START]
        resume = before[-1] if before else kept[0]
        kept.append(PlanBlock(PARTY_START, "Hobbs Cafe", "enjoying Isabella's Valentine's Day party!", "🎉", "invite"))
        kept.append(PlanBlock(PARTY_END, resume.sector, resume.activity, resume.emoji, resume.source, resume.arena))
        return kept

    def ensure_party_in_plan(self, day_idx: int) -> None:
        if day_idx != PARTY_DAY or self.name == "Isabella Rodriguez":
            return
        self.daily_plan = self._insert_party(self.daily_plan)
        self.daily_plan.sort(key=lambda b: b.start_min)
        self.block_idx = -1  # force re-evaluation of the active block


class TinyvilleSimulation:
    def __init__(
        self,
        data_dir: Path,
        agent_count: Optional[int] = None,
        llm_client: Optional[LocalLLMClient] = None,
        embedder: Optional[LocalEmbedder] = None,
        seed: int = 42,
        legacy_diffusion: Optional[bool] = None,
    ):
        self.data_dir = Path(data_dir)
        self.maze = Maze(self.data_dir / "maze")
        self.embedder = embedder or LocalEmbedder()
        self.llm = llm_client if llm_client is not None else build_llm()
        self.seed = seed
        self.rng = random.Random(seed)
        self._lock = threading.RLock()

        self.all_specs: List[Dict[str, Any]] = json.loads(
            (self.data_dir / "personas_n25.json").read_text(encoding="utf-8")
        )
        default_n = int(os.environ.get("DEFAULT_AGENTS", "25"))
        # Story cast for the default 12-resident town: the Valentine's party circle
        # (Isabella + Maria, Klaus, Ayesha, Hailey) and Sam's mayoral circle
        # (Sam + Jennifer, Tom, Latoya, John, Mei, Eddy). Any other count uses the
        # original Smallville ordering, so 25 = Full Smallville.
        self.story_cast = [
            "Isabella Rodriguez", "Maria Lopez", "Klaus Mueller", "Ayesha Khan", "Hailey Johnson",
            "Sam Moore", "Jennifer Moore", "Tom Moreno", "Latoya Williams",
            "John Lin", "Mei Lin", "Eddy Lin",
        ]
        self.agent_count = max(1, min(len(self.all_specs), agent_count or default_n))

        # v0.5: every LLM role waits for the model. Load only slows the simulation clock.
        self.intent_batch = max(1, min(6, _env_int("LLM_INTENT_BATCH", 5)))
        # Daily plans now carry several blocks per resident, so plan fewer residents per call.
        self.plan_batch = max(1, min(4, _env_int("LLM_PLAN_BATCH", 3)))
        self.party_seen: Set[str] = set()
        self.clock_backlog_max = max(1, _env_int("SIM_LLM_BACKLOG_MAX", 4))
        # v0.5.1: new background work is not submitted while this many jobs are already queued.
        # Nothing is dropped; the residents simply ask again on a later tick.
        self.llm_queue_limit = max(2, _env_int("LLM_QUEUE_LIMIT", 8))
        self.queue_deferred = 0
        self.llm_conv_enabled = True if self.llm.enabled else False
        self.llm_reflections = "1" if self.llm.enabled else "0"
        self.llm_adaptive = False
        self.budget_fraction = 1.0
        self.latency_default_s = 2.5
        self.llm_prefetch = False
        self.prefetch_ttl_s = 45.0
        self.conv_line_s = max(0.5, _env_float("LLM_CONV_LINE_S", 2.5))
        self.chat_cooldown = _env_int("CHAT_COOLDOWN_MIN", 50)
        if not self.llm.enabled and legacy_diffusion is not None:
            self.legacy_diffusion = bool(legacy_diffusion)
        elif not self.llm.enabled:
            self.legacy_diffusion = os.environ.get("LEGACY_DIFFUSION", "0") == "1"
        else:
            self.legacy_diffusion = False
        self.news_share_prob = _env_float("NEWS_SHARE_PROB", 0.06)
        self.mayor_share_prob = _env_float("MAYOR_SHARE_PROB", 0.02)
        self.llm_decide_to_talk = bool(self.llm.enabled)
        self.llm_destinations = bool(self.llm.enabled)
        self.llm_poignancy = "1" if self.llm.enabled else "0"
        self.schedule_jitter_min = max(0, min(45, _env_int("SCHEDULE_JITTER_MIN", 15)))
        self._generation = 0
        self._wait_seq = 0
        self._clock_held = False
        self._clock_factor = 1.0
        self._speed_samples: List[Tuple[float, int]] = [(time.monotonic(), 0)]
        self.role_stats: Dict[str, Dict[str, int]] = self._new_role_stats()
        self._pending_decide_pairs: Set[Tuple[str, str]] = set()
        self._poignancy_buffer: List[Tuple[str, int, str]] = []
        self._dest_last_slot: int = -1

        self.agents: Dict[str, Agent] = {}
        self.agent_order: List[str] = []
        self.sim_min: int = 0
        self.speed: float = float(os.environ.get("DEFAULT_SPEED", "2"))
        self.paused: bool = False
        self.llm_conv_stats = self._new_llm_conv_stats()
        self._sim_accum: float = 0.0
        self.prefetches: Dict[Tuple[str, str], Prefetch] = {}
        self._budget_tokens = 3.0
        self._budget_t = time.monotonic()
        self._budget_last_speed = self.speed
        self._budget_target_integral = 0.0  # target LLM conversations, integrated over real time
        self._budget_window_t = time.monotonic()
        self._budget_window_sim = 0
        self._budget_window_calls = 0
        self.budget_stats = {"llm_conv_started": 0, "prefetch_started": 0, "prefetch_used": 0,
                             "prefetch_wasted": 0, "reflect_llm": 0, "template_busy": 0,
                             "template_budget": 0}

        self.conversations: Dict[int, ActiveConversation] = {}
        self.recent_feed: List[Dict[str, Any]] = []
        self._next_conv_id = 1
        self.conv_counts = {"template_smalltalk": 0, "template_news": 0, "llm_news": 0, "llm_smalltalk": 0, "llm_dropped": 0}
        self.intent_batches = 0
        self.lines = LineBank(self.embedder)
        self.relationships = Relationships()
        self.escalation = EscalationScorer()
        self.escalation_stats = {"considered": 0, "escalated": 0}

        # tick performance telemetry
        self._tick_time_s = 0.0
        self._tick_count = 0
        self._tick_max_s = 0.0
        self._cpu_prev = time.process_time()
        self._wall_prev = time.monotonic()
        self._cpu_pct = 0.0

        self._stop = False
        self._ticker_thread: Optional[threading.Thread] = None
        self.tick_errors = 0
        self.ticker_errors = 0
        self.last_tick_error = ""
        self.reset(self.agent_count)

    # ------------------------------------------------------------------ waiting and clock
    def _queue_full_for_new_work(self) -> bool:
        if not self.llm.enabled:
            return False
        depth = self.llm.queue_depth()
        if depth >= self.llm_queue_limit:
            self.queue_deferred += 1
            return True
        return False

    def _llm_enqueue(self, agents, **kw) -> bool:
        """Track which residents are waiting, and ignore replies from a previous town."""
        self._wait_seq += 1
        token = self._wait_seq
        generation = self._generation
        role = kw["job_type"]
        callback = kw["callback"]
        on_drop = kw.get("on_drop")
        for ag in agents:
            ag.wait_jobs[token] = role
            self._refresh_label(ag)

        def release():
            for ag in agents:
                ag.wait_jobs.pop(token, None)
                if self.agents.get(ag.name) is ag:
                    self._refresh_label(ag)

        def done(res):
            with self._lock:
                if generation != self._generation:
                    return
                release()
                callback(res)

        def dropped(reason):
            with self._lock:
                if generation != self._generation:
                    return
                release()
                if on_drop:
                    on_drop(reason)

        stale = kw.get("stale")

        def is_stale():
            return generation != self._generation or (stale is not None and stale())

        kw["callback"] = done
        kw["on_drop"] = dropped
        kw["stale"] = is_stale
        kw["job_key"] = f"{generation}:{kw['job_key']}:{token}"
        ok = self.llm.enqueue(**kw)
        if not ok:
            release()
        return ok

    def pending_llm_work(self) -> int:
        if not self.llm.enabled:
            return 0
        fn = getattr(self.llm, "outstanding", None)
        n = int(fn()) if callable(fn) else int(self._llm_load()[0])
        n += int(bool(self._poignancy_buffer))
        n += int(bool(self.__dict__.get("_pending_reflections")))
        state = self.__dict__.get("_reflection_work")
        if state is not None:
            n += int(bool(state["backlog"]) or state["inflight"] or not state["results"].empty())
        n += int(bool(self.__dict__.get("_midday_reflection_jobs")))
        n += sum(1 for ag in self.agents.values() if ag.dest_waiting is not None and not any(
            r == "destination" for r in ag.wait_jobs.values()))
        return n

    def _pump_llm(self) -> None:
        """Submit deferred work without advancing simulated time. At most one batch per role."""
        if not self.llm.enabled:
            return
        day_idx, mod = self._day(), self._mod()
        self._maybe_request_intents(day_idx, mod)
        self._maybe_request_destinations(day_idx, mod)
        self._maybe_request_poignancy()
        self._nightly_reflection_tick(day_idx, mod, evening_enqueue=False)
        self._drain_reflections(day_idx)

    def _clock_speed_factor(self) -> float:
        if not self.llm.enabled:
            self._clock_held = False
            self._clock_factor = 1.0
            return 1.0
        n = self.pending_llm_work()
        nxt = START_DT + timedelta(minutes=self.sim_min + 1)
        midnight = nxt.hour == 0 and nxt.minute == 0
        awake = [ag for ag in self.agents.values() if not ag.asleep]
        everyone_waiting = bool(awake) and all(self._agent_waiting(ag) for ag in awake)
        soft = self.clock_backlog_max
        hard = soft * 3
        if n == 0:
            self._clock_held = False
        elif midnight or everyone_waiting:
            self._clock_held = True
            self._clock_factor = 0.0
            return 0.0
        elif self._clock_held:
            # Hysteresis: after a large backlog, resume once it has drained to the soft limit.
            if n <= soft:
                self._clock_held = False
            elif self.__dict__.get("_held_for_backlog", False):
                self._clock_factor = 0.0
                return 0.0
            else:
                self._clock_held = False
        if n >= hard:
            self._clock_held = True

        if n == 0:
            factor = 1.0
        elif self._clock_held:
            factor = 0.0
        elif n < soft:
            factor = 1.0 / (1.0 + 0.25 * n)
        else:
            factor = 1.0 / (1.0 + 0.5 * n)
        self._held_for_backlog = self._clock_held and n > soft
        self._clock_factor = factor
        return factor

    def effective_speed(self) -> float:
        samples = self._speed_samples
        if len(samples) < 2:
            return 0.0
        (t0, s0), (t1, s1) = samples[0], samples[-1]
        return (s1 - s0) / (t1 - t0) if t1 > t0 else 0.0

    def throttle_metrics(self) -> Dict[str, Any]:
        return {
            "mode": "wait_for_llm" if self.llm.enabled else "llm_disabled",
            "requested_speed": self.speed,
            "effective_speed": round(self.effective_speed(), 3),
            "clock_factor": round(self._clock_factor, 3),
            "clock_held": self._clock_held,
            "pending_jobs": self.pending_llm_work(),
            "backlog_max": self.clock_backlog_max,
            "waiting_agents": sum(1 for ag in self.agents.values() if ag.wait_jobs or ag.dest_waiting is not None),
        }

    # ------------------------------------------------------------------ lifecycle
    def start_background_ticker(self) -> None:
        if self._ticker_thread is not None:
            return
        self._ticker_thread = threading.Thread(target=self._ticker_loop, name="sim-ticker", daemon=True)
        self._ticker_thread.start()

    def stop(self) -> None:
        self._stop = True
        if self._ticker_thread:
            self._ticker_thread.join(timeout=2.0)
        state = self.__dict__.get("_reflection_work")
        if state is not None and state["thread"] is not None:
            state["jobs"].put(None)
            state["thread"].join(timeout=2.0)
        self.llm.stop()

    @staticmethod
    def _new_role_stats() -> Dict[str, Dict[str, int]]:
        roles = ("conversation", "decide_to_talk", "destination", "daily_intent", "replan", "reflection", "poignancy", "interview")
        return {r: {"attempted": 0, "completed": 0, "fallbacks": 0} for r in roles}

    def _note_role(self, role: str, field: str, n: int = 1) -> None:
        st = self.role_stats.setdefault(role, {"attempted": 0, "completed": 0, "fallbacks": 0})
        st[field] = st.get(field, 0) + n

    @staticmethod
    def _new_llm_conv_stats() -> Dict[str, Any]:
        return {"shown": 0, "discarded": 0, "wait_s": 0.0, "wait_count": 0,
                "timeouts": 0, "failures": 0, "shown_news": 0, "shown_smalltalk": 0,
                "shown_prefetched": 0}

    # ------------------------------------------------------------------ adaptive LLM budget
    def _llm_latency(self) -> float:
        fn = getattr(self.llm, "latency_estimate", None)
        lat = fn() if callable(fn) else 0.0
        if not lat or lat <= 0:
            st = self.llm.stats() if hasattr(self.llm, "stats") else {}
            lat = float(st.get("avg_latency_s") or 0.0)
        return lat if lat and lat > 0 else self.latency_default_s

    def _llm_slots(self) -> int:
        fn = getattr(self.llm, "conversation_load", None)
        if callable(fn):
            return fn()[1]
        return max(1, int(getattr(self.llm, "workers", 2) or 2))

    def _llm_load(self) -> Tuple[int, int]:
        fn = getattr(self.llm, "conversation_load", None)
        if callable(fn):
            return fn()
        return self.llm.queue_depth(), self._llm_slots()



    def _take_budget(self, cost: float = 1.0) -> bool:
        return True


    def _budget_available(self) -> bool:
        return True

    def _gpu_has_free_slot(self) -> bool:
        return True

    def _gpu_idle(self) -> bool:
        return True

    def llm_conversation_metrics(self) -> Dict[str, Any]:
        with self._lock:
            m = self.llm_conv_stats
            avg = round(m["wait_s"] / m["wait_count"], 2) if m["wait_count"] else 0.0
            resolved = m["shown"] + m["discarded"]

            return {
                "llm_conversations_shown": m["shown"],
                "llm_conversations_discarded": m["discarded"],
                "llm_conversations_shown_share": round(m["shown"] / resolved, 3) if resolved else None,
                "llm_conversations_avg_wait_s": avg,
                "llm_conversations_waiting": sum(
                    1 for c in self.conversations.values() if c.realtime and c.llm_state == "queued"
                ),
                "llm_conversations_timeouts": m["timeouts"],
                "llm_conversations_failures": m["failures"],
                "llm_conversations_shown_by_kind": {
                    "news": m["shown_news"], "smalltalk": m["shown_smalltalk"],
                    "prefetched": m["shown_prefetched"],
                },
                "llm_throttle": self.throttle_metrics(),
            }

    def _agent_waiting(self, ag: Agent) -> bool:
        return bool(ag.wait_jobs) or ag.dest_waiting is not None

    def _finish_conversation(self, conv: ActiveConversation) -> None:
        if self.conversations.get(conv.conv_id) is not conv:
            return
        if conv.prefetched:
            for key, pf in list(self.prefetches.items()):
                if pf.conv_id == conv.conv_id:
                    del self.prefetches[key]
        for pname in conv.participants:
            ag = self.agents.get(pname)
            if ag and ag.active_conv_id == conv.conv_id:
                ag.chat_partner = None
                ag.active_conv_id = None
                if conv.realtime and not self._agent_waiting(ag):
                    # Real-time chats can end between ticks (or while paused).
                    # Apply the current schedule and resume the interrupted route now.
                    self._apply_block(ag, self._day(), self._mod())
                    if not ag.path and ag.target_tile and ag.tile != ag.target_tile and not self._agent_waiting(ag):
                        ag.path = self.maze.find_path(ag.tile, ag.target_tile)
                        if ag.path and ag.path[0] == ag.tile:
                            ag.path.pop(0)
                        ag.arrived = not ag.path
                        ag.last_repath_min = self.sim_min
                self._refresh_label(ag)
        del self.conversations[conv.conv_id]

    def _fallback_conversation(self, conv: ActiveConversation, reason: str) -> None:
        """Stanford create_conversation fail-safe: both residents say "Hi!"."""
        if self.conversations.get(conv.conv_id) is not conv or conv.llm_state != "queued":
            return
        now = time.monotonic()
        conv.turns = [{"speaker": n, "text": "Hi!"} for n in conv.participants]
        conv.summary = "Hi! / Hi!"
        conv.source = "fail_safe"
        conv.llm_state = "dropped"
        conv.play_at = now
        m = self.llm_conv_stats
        m["discarded"] += 1
        m["wait_s"] += max(0.0, now - conv.requested_at)
        m["wait_count"] += 1
        m["failures"] += 1
        self.conv_counts["llm_dropped"] += 1
        self._note_role("conversation", "fallbacks")
        a = self.agents.get(conv.participants[0])
        b = self.agents.get(conv.participants[1])
        if a and b:
            for x, y in ((a, b), (b, a)):
                x.memory.add(conv.summary, kind="chat", sim_min=self.sim_min, partner=y.name)
            self._log_feed("chat", f'{a.first_name} and {b.first_name} said "Hi!"', [a.name, b.name])

    def _update_conversations(self) -> None:
        now = time.monotonic()
        for conv in list(self.conversations.values()):
            if conv.llm_state == "queued":
                continue
            if not conv.realtime:
                if self.sim_min >= conv.end_min:
                    self._finish_conversation(conv)
                continue
            if now - conv.play_at >= len(conv.turns) * conv.line_s:
                self._finish_conversation(conv)
        self._expire_prefetches(now)

    def _ticker_loop(self) -> None:
        """Background clock. An exception is logged and counted, never allowed to stop the town."""
        last = time.monotonic()
        while not self._stop:
            time.sleep(0.25)
            now = time.monotonic()
            dt = min(1.0, now - last)
            last = now
            try:
                self._ticker_step(dt)
            except Exception as exc:
                self.ticker_errors += 1
                self.last_tick_error = f"ticker loop: {type(exc).__name__}: {exc}"[:300]
                print(f"Tinyville ticker error at sim_min {self.sim_min}; continuing:", flush=True)
                traceback.print_exc()

    def _ticker_step(self, dt: float) -> None:
        with self._lock:
            t0 = time.perf_counter()
            # Finished dialogue is removed whether the simulation is paused or running.
            if self.conversations or self.prefetches:
                self._update_realtime_paused()
            if not (self.paused or self.speed <= 0 or self.__dict__.get("_waiting_for_model", False)):
                if self.llm.enabled and self.sim_min > 0:
                    self._pump_llm()
                factor = self._clock_speed_factor()
                if factor <= 0:
                    self._sim_accum = 0.0
                else:
                    self._sim_accum += dt * self.speed * factor
                    steps = int(self._sim_accum)
                    if steps > 0:
                        self._sim_accum -= steps
                        for _ in range(min(steps, 12)):
                            if self.llm.enabled and self._clock_speed_factor() <= 0:
                                self._sim_accum = 0.0
                                break
                            self.step_one_minute()
            elapsed = time.perf_counter() - t0
            self._loop_max_s = max(getattr(self, "_loop_max_s", 0.0), elapsed)
            self._speed_samples.append((time.monotonic(), self.sim_min))
            while len(self._speed_samples) > 2 and self._speed_samples[-1][0] - self._speed_samples[1][0] >= 60.0:
                self._speed_samples.pop(0)

    def _update_realtime_paused(self) -> None:
        now = time.monotonic()
        for conv in list(self.conversations.values()):
            if not conv.realtime or conv.llm_state == "queued":
                continue
            if now - conv.play_at >= len(conv.turns) * conv.line_s:
                self._finish_conversation(conv)
        self._expire_prefetches(now)

    def reset(self, agent_count: Optional[int] = None) -> None:
        with self._lock:
            if agent_count is not None:
                self.agent_count = max(1, min(len(self.all_specs), int(agent_count)))
            self._generation += 1
            cancel = getattr(self.llm, "cancel_queued", None)
            if callable(cancel):
                cancel()
            self._clock_held = False
            self._clock_factor = 1.0
            self._speed_samples = [(time.monotonic(), 0)]
            self._midday_reflection_jobs = []
            self.rng = random.Random(self.seed)
            self.sim_min = 0
            self._sim_accum = 0.0
            self.agents.clear()
            self.agent_order.clear()
            self.conversations.clear()
            self.recent_feed.clear()
            self._next_conv_id = 1
            self.conv_counts = {"template_smalltalk": 0, "template_news": 0, "llm_news": 0, "llm_smalltalk": 0, "llm_dropped": 0}
            self.llm_conv_stats = self._new_llm_conv_stats()
            self.prefetches.clear()
            self._pending_reflections = []
            self._pending_decide_pairs.clear()
            self._poignancy_buffer.clear()
            self._dest_last_slot = -1
            self.role_stats = self._new_role_stats()
            if self.__dict__.get("_reflection_work") is not None:
                self._reflection_work["backlog"].clear()
            self._budget_tokens = 3.0
            self._budget_t = time.monotonic()
            self._budget_target_integral = 0.0
            for k in self.budget_stats:
                self.budget_stats[k] = 0
            for spec in self._select_specs(self.agent_count):
                ag = Agent(spec, self.maze, self.embedder, self.rng)
                ag.daily_plan = ag.build_schedule(0, self.maze, self.rng, self.schedule_jitter_min)
                ag.plan_day = 0
                self.agents[ag.name] = ag
                self.agent_order.append(ag.name)
            self._resetting = True
            for n in self.agent_order:
                self._apply_block(self.agents[n], 0, self._mod(), force=True)
            self._resetting = False
            if self.llm.enabled:
                for n in self.agent_order:
                    ag = self.agents[n]
                    def on_memory(node, name=n):
                        self._queue_poignancy(name, node.node_id, node.description)
                    ag.memory.on_unscored = on_memory
            self._seed_relationships()
            self._log_feed("system", f"Tinyville started with {self.agent_count} residents on Mon Feb 13, 2023 at 08:15.")

    def _select_specs(self, n: int) -> List[Dict[str, Any]]:
        if n == 12:
            by_name = {sp["name"]: sp for sp in self.all_specs}
            return [by_name[x] for x in self.story_cast if x in by_name]
        return self.all_specs[:n]

    def _seed_relationships(self) -> None:
        """Seed affinity from the Smallville bootstrap memories (family, housemates, friends, dislike)."""
        self.relationships = Relationships()
        names = list(self.agent_order)
        specs = {sp["name"]: sp for sp in self.all_specs}
        for a in names:
            text = " ".join(specs[a].get("initial_memories", [])).lower()
            for b in names:
                if a == b:
                    continue
                bl = b.lower()
                idx = text.find(bl)
                if idx < 0:
                    continue
                window = text[max(0, idx - 60): idx + len(bl) + 60]
                if any(w in window for w in ("do not like", "annoying", "pushy", "coward")):
                    self.relationships.seed(a, b, -0.3)
                elif any(w in window for w in ("wife", "husband", "son", "mother", "father", "family")):
                    self.relationships.seed(a, b, 0.6)
                elif any(w in window for w in ("friend", "housemate", "neighbor", "neighbour")):
                    self.relationships.seed(a, b, 0.35)
                else:
                    self.relationships.seed(a, b, 0.15)

    # ------------------------------------------------------------------ time helpers
    def current_datetime(self) -> datetime:
        return START_DT + timedelta(minutes=self.sim_min)

    def _mod(self) -> int:
        dt = self.current_datetime()
        return dt.hour * 60 + dt.minute

    def _day(self) -> int:
        return (self.current_datetime().date() - START_DT.date()).days

    def _log_feed(self, kind: str, text: str, participants: Optional[List[str]] = None) -> None:
        self.recent_feed.append({
            "time": self.current_datetime().strftime("%a %H:%M"),
            "sim_min": self.sim_min,
            "kind": kind,
            "text": text,
            "participants": participants or [],
        })
        if len(self.recent_feed) > 60:
            del self.recent_feed[:-60]

    def step_sim(self, minutes: int) -> None:
        with self._lock:
            for _ in range(minutes):
                self.step_one_minute()

    # ------------------------------------------------------------------ schedule / movement
    def _sector_of(self, tile: Tile) -> str:
        return self.maze.tile_info(tile[0], tile[1])["sector"]

    def _apply_block(self, ag: Agent, day_idx: int, mod: int, force: bool = False) -> None:
        idx = 0
        for i, b in enumerate(ag.daily_plan):
            if b.start_min <= mod:
                idx = i
        blk = ag.daily_plan[idx]
        if self.llm.enabled and day_idx > 0 and mod < ag.daily_plan[0].start_min:
            # The new day's first activity has not started; keep sleeping at home.
            ag.dest_waiting = None
            ag.path = []
            ag.asleep = True
            ag.block = None
            ag.block_idx = -1
            if not ag.wait_jobs and not ag.chat_partner:
                ag.current_activity = "sleeping"
                ag.current_emoji = "😴"
            return
        if (self.llm.enabled and not self.__dict__.get("_resetting", False)
                and blk.source == "template" and blk.activity != "sleeping"):
            ag.path = []
            ag.dest_waiting = blk
            self._refresh_label(ag)
            return
        ag.dest_waiting = None
        if idx == ag.block_idx and not force and ag.block is blk:
            return
        ag.block_idx = idx
        blk = ag.daily_plan[idx]
        ag.block = blk
        ag.asleep = blk.activity == "sleeping"
        target = self.maze.pick_tile(blk.sector, blk.arena, rng=self.rng)
        ag.target_tile = target
        if ag.tile == target:
            ag.path = []
        else:
            ag.path = self.maze.find_path(ag.tile, target)
            if ag.path and ag.path[0] == ag.tile:
                ag.path.pop(0)
        ag.arrived = not ag.path
        ag.last_repath_min = self.sim_min
        self._refresh_label(ag)

    def _refresh_label(self, ag: Agent) -> None:
        """Activity label and location always derive from the same schedule entry + actual position."""
        blk = ag.block
        here = self._sector_of(ag.tile) or ag.current_sector
        ag.current_sector = here
        if ag.chat_partner:
            ag.current_activity = f"chatting with {ag.chat_partner.split(' ')[0]}"
            ag.current_emoji = "💬"
            return
        if ag.wait_jobs or ag.dest_waiting is not None:
            role = next(iter(ag.wait_jobs.values()), "destination")
            ag.current_activity = {
                "decide_to_talk": "deciding whether to talk",
                "conversation": "chatting",
                "destination": "deciding where to go",
                "daily_intent": "planning the day",
                "poignancy": "thinking",
                "rsvp": "deciding about the party",
                "reflection": "reflecting",
            }.get(role, "thinking")
            ag.current_emoji = "💭"
            return
        if blk is None:
            if ag.asleep:
                ag.current_activity = "sleeping"
                ag.current_emoji = "😴"
            return
        if ag.path:
            if blk.activity == "sleeping":
                ag.current_activity = "heading home to sleep"
            else:
                ag.current_activity = f"walking to {blk.sector}"
            ag.current_emoji = "🚶"
            return
        if here and here != blk.sector:
            # Standing somewhere else (e.g. stopped mid-route): describe the walk, never the destination activity.
            ag.current_activity = f"heading to {blk.sector}"
            ag.current_emoji = "🚶"
            return
        ag.current_activity = blk.activity
        ag.current_emoji = blk.emoji

    def _step_agent_movement(self, ag: Agent, day_idx: int, mod: int) -> None:
        if ag.wait_jobs:
            return
        if ag.plan_day != day_idx:
            ag.dest_waiting = None
            ag.daily_plan = ag.build_schedule(day_idx, self.maze, self.rng, self.schedule_jitter_min)
            ag.plan_day = day_idx
            if day_idx != PARTY_DAY:
                ag.party_planned = False
            ag.replan_pending = False
            ag.block_idx = -1
            ag.block = None

        if ag.chat_partner is not None:
            return

        self._apply_block(ag, day_idx, mod)

        # Resume walking if the route was interrupted (e.g. a chat stopped them mid-way)
        if ag.dest_waiting is not None:
            return
        if (
            ag.block is not None
            and not ag.path and ag.target_tile and ag.tile != ag.target_tile
            and self._sector_of(ag.tile) != ag.block.sector
            and self.sim_min - ag.last_repath_min >= 2
        ):
            ag.path = self.maze.find_path(ag.tile, ag.target_tile)
            if ag.path and ag.path[0] == ag.tile:
                ag.path.pop(0)
            ag.arrived = not ag.path
            ag.last_repath_min = self.sim_min
            self._refresh_label(ag)

        if not ag.path and not ag.arrived and ag.target_tile and self.sim_min - ag.last_repath_min >= 10:
            ag.path = self.maze.find_path(ag.tile, ag.target_tile)
            if ag.path and ag.path[0] == ag.tile:
                ag.path.pop(0)
            ag.last_repath_min = self.sim_min

        moved = False
        for _ in range(3):
            if not ag.path:
                break
            nx, ny = ag.path.pop(0)
            dx, dy = nx - ag.tile[0], ny - ag.tile[1]
            if abs(dx) >= abs(dy):
                ag.facing = "right" if dx > 0 else "left"
            else:
                ag.facing = "down" if dy > 0 else "up"
            ag.tile = (nx, ny)
            moved = True
        if moved:
            if not ag.path:
                ag.arrived = True
            self._refresh_label(ag)
        elif not ag.arrived and not ag.path:
            ag.arrived = True
            self._refresh_label(ag)

    def _note_tick_error(self, exc: BaseException, where: str) -> None:
        self.tick_errors += 1
        self.last_tick_error = f"{where}: {type(exc).__name__}: {exc}"[:300]
        print(f"Tinyville tick error at sim_min {self.sim_min} ({where}); skipping and continuing:", flush=True)
        traceback.print_exc()

    def ticker_metrics(self) -> Dict[str, Any]:
        thread = self._ticker_thread
        return {
            "tick_errors": self.tick_errors,
            "ticker_errors": self.ticker_errors,
            "last_error": self.last_tick_error,
            "ticker_alive": bool(thread is not None and thread.is_alive()),
        }

    # ------------------------------------------------------------------ main tick
    def step_one_minute(self) -> None:
        with self._lock:
            t0 = time.perf_counter()
            self.sim_min += 1
            day_idx = self._day()
            mod = self._mod()

            # 1. Close finished conversations and expire real-time LLM waits
            self._update_conversations()

            # 2. Plans, movement
            for name in self.agent_order:
                try:
                    self._step_agent_movement(self.agents[name], day_idx, mod)
                except Exception as exc:
                    self._note_tick_error(exc, f"movement of {name}")

            # 3. Daily LLM plans/intents, batched destination choice, and RSVP resolution
            if self.llm.enabled:
                self._maybe_request_intents(day_idx, mod)
                if self.llm_destinations:
                    self._maybe_request_destinations(day_idx, mod)
        
            # 4. Nightly + poignancy-triggered reflection
            self._nightly_reflection_tick(day_idx, mod)
            if self.llm.enabled and self.sim_min % 20 == 5:
                self._maybe_midday_reflection(day_idx, mod)

            # 5. Encounters (with LLM replies pre-fetched for pairs about to meet)
            if self.sim_min % 3 == 0:
                if self.llm_prefetch and self.llm_conv_enabled and self.llm.enabled and self.legacy_diffusion:
                    self._maybe_prefetch(day_idx)
                self._check_encounters(mod, day_idx)

            if self.llm.enabled:
                self._drain_reflections(day_idx)
                self._maybe_request_poignancy()

            # 5b. Party attendance: residents seen at Hobbs Cafe during the party.
            if day_idx == PARTY_DAY and PARTY_START <= mod < PARTY_END:
                for name in self.agent_order:
                    ag = self.agents[name]
                    if ag.current_sector == "Hobbs Cafe" and not ag.path:
                        self.party_seen.add(name)

            # 6. Drop stale LLM jobs
            if self.llm.enabled and self.sim_min % 2 == 0:
                self.llm.sweep_stale()

            dtick = time.perf_counter() - t0
            self._tick_time_s += dtick
            self._tick_count += 1
            if dtick > self._tick_max_s:
                self._tick_max_s = dtick

    @staticmethod
    def _rsvp_result_ok(res: Dict[str, Any]) -> bool:
        for item in res.get("decisions", []):
            reason = clean_model_text(item.get("reason")) if isinstance(item, dict) else ""
            if reason and (not is_english(reason) or is_fragment(reason, min_words=1)):
                return False
        return True

    @staticmethod
    def _reflection_result_ok(res: Dict[str, Any]) -> bool:
        return good_text(res.get("insight"), min_words=3)

    @staticmethod
    @staticmethod
    def _blocks_ok(blocks: Any) -> bool:
        if not isinstance(blocks, list) or not blocks:
            return False
        for b in blocks:
            if not isinstance(b, dict):
                return False
            act = clean_model_text(b.get("activity"))
            if not act or placeholder_text(act) or not is_english(act) or is_fragment(act, min_words=1):
                return False
            if cut_at_limit(act, PLAN_BLOCK_LIMIT):
                return False
        return True

    @staticmethod
    def _replan_result_ok(res: Dict[str, Any]) -> bool:
        return TinyvilleSimulation._blocks_ok(res.get("blocks"))

    @staticmethod
    def _intent_result_ok(res: Dict[str, Any]) -> bool:
        for item in res.get("plans", []) or []:
            if not isinstance(item, dict) or not good_text(item.get("intent"), min_words=2):
                return False
            if placeholder_text(item.get("intent")) or cut_at_limit(item.get("intent"), 120):
                return False
            if clean_model_text(item.get("intent")).lower().strip(" .!") in ("wake up", "waking up", "wake up and start the day"):
                return False
            if "blocks" in item:
                if not TinyvilleSimulation._blocks_ok(item.get("blocks")):
                    return False
                continue
            act = clean_model_text(item.get("override_activity"))
            if act and act.lower() != "none" and (not is_english(act) or is_fragment(act, min_words=1)):
                return False
        return True

    @staticmethod
    def _destination_result_ok(res: Dict[str, Any]) -> bool:
        for item in res.get("choices", []) or []:
            act = clean_model_text(item.get("activity")) if isinstance(item, dict) else ""
            if not act or placeholder_text(act) or not is_english(act) or is_fragment(act, min_words=1):
                return False
            if cut_at_limit(act, 110):
                return False
        return True

    # ------------------------------------------------------------------ encounters
    def _check_encounters(self, mod: int, day_idx: int) -> None:
        # Waiting or playing LLM conversations must not prevent other residents
        # from starting their own conversations.
        ordinary = sum(1 for c in self.conversations.values() if not c.realtime)
        if ordinary >= max(2, self.agent_count // 4):
            return
        cands = [
            self.agents[n] for n in self.agent_order
            if self.agents[n].chat_partner is None and not self.agents[n].asleep and not self._agent_waiting(self.agents[n])
        ]
        self.rng.shuffle(cands)
        for i in range(len(cands)):
            a = cands[i]
            if a.chat_partner is not None:
                continue
            for j in range(i + 1, len(cands)):
                b = cands[j]
                if b.chat_partner is not None:
                    continue
                last = a.pair_last_chat.get(b.name)
                if last is not None and self.sim_min - last < self.chat_cooldown:
                    continue
                dist = abs(a.tile[0] - b.tile[0]) + abs(a.tile[1] - b.tile[1])
                if dist > 6:
                    same_public = a.current_sector == b.current_sector and a.current_sector in PUBLIC_HUBS
                    if not (same_public and dist <= 14 and not a.path and not b.path):
                        continue
                if self.legacy_diffusion:
                    news = self._news_between(a, b)
                    if news:
                        news = [t for t in news if self.rng.random() < self._share_prob(t, a, b)]
                    if (a.path or b.path) and not news and self.rng.random() > 0.35:
                        continue
                    self._start_conversation(a, b, day_idx, news)
                    break

                # Every eligible encounter asks the LLM whether to talk, as Stanford does.
                pair = self._pair_key(a, b)
                if pair in self._pending_decide_pairs:
                    continue
                if self.llm.enabled:
                    if self._queue_full_for_new_work():
                        break
                    self._enqueue_decide_to_talk(a, b, day_idx)
                    break
                # Explicit LLM-disabled mode only.
                self._start_conversation(a, b, day_idx, [])
                break

    def _share_prob(self, topic: str, a: Agent, b: Agent) -> float:
        base = self.mayor_share_prob if topic == "mayor" else self.news_share_prob
        teller = (a if a.knows_party else b) if topic == "party" else (a if a.knows_mayor else b)
        # The originators are eager to spread their own news (Isabella invites everyone;
        # Sam tells neighbours he is running).
        if topic == "party" and teller.name == "Isabella Rodriguez":
            return min(1.0, base * 2.2)
        if topic == "mayor" and teller.name == "Sam Moore":
            return min(1.0, base * 2.2)
        return base

    @staticmethod
    def _news_between(a: Agent, b: Agent) -> List[str]:
        topics = []
        if a.knows_party != b.knows_party:
            topics.append("party")
        if a.knows_mayor != b.knows_mayor:
            topics.append("mayor")
        return topics

    def _relationship_line(self, a: Agent, b: Agent) -> str:
        if b.name in a.met:
            return "familiar"
        a.met.add(b.name)
        b.met.add(a.name)
        return "new"

    def _template_smalltalk(self, a: Agent, b: Agent, rel: str) -> Tuple[List[Dict[str, str]], str]:
        """Small talk from the MiniLM-retrieved line bank + slot filling (no LLM)."""
        place = a.current_sector or "town"
        a_act = a.block.activity if a.block else a.current_activity
        b_act = b.block.activity if b.block else b.current_activity
        hour = self._mod() // 60
        tod = "morning" if hour < 12 else ("evening" if hour >= 18 else "afternoon")
        tone = self.relationships.tone(a.name, b.name, b.name in a.met or rel != "new")
        place_tag = (
            "home" if any(w in place for w in ("apartment", "house", "Dorm", "co-living"))
            else "cafe" if "Cafe" in place
            else "park" if "Park" in place
            else "pub" if "Pub" in place
            else "college" if "College" in place
            else "store" if ("Market" in place or "Supply" in place)
            else "home"
        )

        def pick(kind: str, speaker: Agent, other: Agent, activity: str, tone_: str) -> str:
            q = f"{tone_} {kind} {tod} {place_tag} {place}"
            line = self.lines.pick(q, tone_, kind, self.rng, speaker.name, tod=tod, place_tag=place_tag)
            act = activity
            for pron in ("his ", "her ", "their "):
                act = act.replace(pron, "my ")
            return fill_slots(line, other=other.first_name, me=speaker.first_name, me_other=other.first_name, place=place, activity=act)

        t1 = pick("greeting", a, b, a_act, tone)
        t2 = pick("reply", b, a, b_act, tone)
        t3 = pick("closing", a, b, a_act, tone)
        turns = [{"speaker": a.name, "text": t1}, {"speaker": b.name, "text": t2}, {"speaker": a.name, "text": t3}]
        summary = f"{a.name} and {b.name} made small talk at {place}."
        return turns, summary

    def _template_news(self, a: Agent, b: Agent, topics: List[str]) -> Tuple[List[Dict[str, str]], str]:
        turns: List[Dict[str, str]] = []
        bits: List[str] = []
        for topic in topics:
            if topic == "party":
                teller, hearer = (a, b) if a.knows_party else (b, a)
                if teller.name == "Isabella Rodriguez":
                    line = f"Hi {hearer.first_name}! I'm having a Valentine's Day party at Hobbs Cafe tomorrow, Feb 14, from 5pm. Would you like to come?"
                    if self._day() == PARTY_DAY:
                        line = f"Hi {hearer.first_name}! I'm having a Valentine's Day party at Hobbs Cafe today from 5pm. Would you like to come?"
                else:
                    line = f"Hey {hearer.first_name}, did you hear? Isabella is having a Valentine's Day party at Hobbs Cafe on Feb 14 from 5pm!"
                reply = f"Oh, that sounds lovely, {teller.first_name}! I'd love to come to the Valentine's Day party."
                bits.append(f"{teller.name} told {hearer.name} about Isabella's Valentine's Day party at Hobbs Cafe on Feb 14 from 5pm")
            else:
                teller, hearer = (a, b) if a.knows_mayor else (b, a)
                if teller.name == "Sam Moore":
                    line = f"Hey {hearer.first_name}, I wanted to tell you: I'm running for mayor in the upcoming local election!"
                    reply = f"That's great news, Sam! Good luck with your mayoral campaign."
                else:
                    line = f"Hey {hearer.first_name}, have you heard? Sam Moore is running for mayor in the local election."
                    reply = f"Really? I didn't know Sam Moore was running for mayor. Thanks for telling me, {teller.first_name}!"
                bits.append(f"{teller.name} told {hearer.name} that Sam Moore is running for mayor in the local election")
            turns.append({"speaker": teller.name, "text": line})
            turns.append({"speaker": hearer.name, "text": reply})
        return turns[:4], "; ".join(bits) + "."

    def _enqueue_decide_to_talk(self, a: Agent, b: Agent, day_idx: int) -> bool:
        """Compact GBNF choice: should this pair stop to talk, and about what?"""
        pair = self._pair_key(a, b)
        self._pending_decide_pairs.add(pair)
        self._note_role("decide_to_talk", "attempted")
        place = a.current_sector or "Smallville"
        a_act = a.block.activity if a.block else a.current_activity
        b_act = b.block.activity if b.block else b.current_activity
        # Stanford decide_to_talk_v2 adapted to compact GBNF JSON.
        a_mems = a.memory.retrieve(f"{b.name} {place}", self.sim_min, top_k=2)
        rel_note = self.relationships.get_note(a.name, b.name)
        rel_str = f" Note: {rel_note}." if rel_note else ""
        a_mem_s = " ".join(clip_words(m.description, 90) for m in a_mems)
        last = a.pair_last_chat.get(b.name)
        last_txt = (
            f"{a.name} and {b.name} last chatted {self.sim_min - last} minutes ago."
            if last is not None else f"{a.name} and {b.name} have not chatted today."
        )
        a_desc = f"{a.name} is on the way to {a_act}" if a.path else f"{a.name} is currently {a_act}"
        b_desc = f"{b.name} is on the way to {b_act}" if b.path else f"{b.name} is currently {b_act}"
        user = (
            f"Context: {a.name} ({a.innate}; {a.role}) sees {b.name} ({b.role}) at {place}.{rel_str} "
            f"{a.first_name}'s memories: {a_mem_s or 'nothing special'}.\n"
            f"Right now it is {self.current_datetime().strftime('%B %d, %H:%M')}. {last_txt}\n"
            f"{a_desc}. {b_desc}.\n"
            f"Question: Would {a.name} initiate a conversation with {b.name} right now? "
            f"(Say false if they are busy, focused, or just chatted; true if they would naturally greet or talk.)\n"
            f'Return JSON: {{"talk": true/false, "topic": "none"|"smalltalk"|"memory"|"party"|"mayor"}}.'
        )
        enqueued_min = self.sim_min

        def on_done(res: Optional[Dict[str, Any]]) -> None:
            with self._lock:
                self._pending_decide_pairs.discard(pair)
                if self.agents.get(a.name) is not a or self.agents.get(b.name) is not b:
                    return
                if not res or not isinstance(res.get("talk"), bool):
                    # Stanford decide_to_talk fail-safe is "yes".
                    self._note_role("decide_to_talk", "fallbacks")
                    self._start_conversation(a, b, self._day(), [], force_llm=True)
                    return
                self._note_role("decide_to_talk", "completed")
                if not bool(res.get("talk")):
                    a.pair_last_chat[b.name] = self.sim_min - max(0, self.chat_cooldown - 15)
                    b.pair_last_chat[a.name] = self.sim_min - max(0, self.chat_cooldown - 15)
                    return
                topic = str(res.get("topic", "smalltalk")).strip().lower()
                hint_topics = []  # v0.4.1: never suggest a news topic
                self._start_conversation(a, b, self._day(), [], chosen_topic=topic, force_llm=True, hint_topics=hint_topics)

        ok = self._llm_enqueue(agents=[a, b],
            priority=2,
            job_key=f"decide:{pair[0]}:{pair[1]}:{enqueued_min}",
            job_type="decide_to_talk",
            system_prompt=SYSTEM_PREFIX,
            user_prompt=user,
            schema_name="decide_to_talk",
            schema=DECIDE_TO_TALK_SCHEMA,
            max_tokens=20,
            callback=on_done,
            grammar=decide_to_talk_grammar(),
        )
        if not ok:
            self._pending_decide_pairs.discard(pair)
            return False
        if self.llm_adaptive:
            self._take_budget(0.35)
        return True

    def _start_conversation(
        self,
        a: Agent,
        b: Agent,
        day_idx: int,
        news: List[str],
        chosen_topic: str = "",
        force_llm: bool = False,
        hint_topics: Optional[List[str]] = None,
    ) -> None:
        cid = self._next_conv_id
        self._next_conv_id += 1
        a.chat_partner, b.chat_partner = b.name, a.name
        a.active_conv_id = b.active_conv_id = cid
        a.path, b.path = [], []
        a.pair_last_chat[b.name] = self.sim_min
        b.pair_last_chat[a.name] = self.sim_min
        if b.tile[0] >= a.tile[0]:
            a.facing, b.facing = "right", "left"
        else:
            a.facing, b.facing = "left", "right"

        rel = self._relationship_line(a, b)
        effective_news = news if self.legacy_diffusion else []
        if self.llm.enabled:
            turns, summary = [], ""
            kind = "smalltalk"
        elif effective_news:
            turns, summary = self._template_news(a, b, effective_news)
            kind = "news"
            self.conv_counts["template_news"] += 1
        else:
            turns, summary = self._template_smalltalk(a, b, rel)
            kind = "news" if (hint_topics and not self.legacy_diffusion) else "smalltalk"
            self.conv_counts["template_smalltalk"] += 1

        conv = ActiveConversation(
            conv_id=cid,
            participants=(a.name, b.name),
            sector=a.current_sector or "Smallville",
            started_min=self.sim_min,
            turns=turns,
            summary=summary,
            kind=kind,
            source="pending" if self.llm.enabled else "template",
            llm_state="none",
            end_min=self.sim_min + (12 if (effective_news or hint_topics) else 8),
            topics=list(effective_news or hint_topics or []),
        )
        self.conversations[cid] = conv
        self._refresh_label(a)
        self._refresh_label(b)

        if self.legacy_diffusion:
            self.relationships.bump(a.name, b.name, 0.08 if effective_news else 0.04)
            a.memory.add(summary, kind="chat", sim_min=self.sim_min, partner=b.name)
            b.memory.add(summary, kind="chat", sim_min=self.sim_min, partner=a.name)
            self._log_feed("chat", summary, [a.name, b.name])
            if "party" in effective_news:
                for x, y in ((a, b), (b, a)):
                    if not x.knows_party:
                        x.knows_party = True
                        x.party_invited_by = y.name
            if "mayor" in effective_news:
                for x, y in ((a, b), (b, a)):
                    if not x.knows_mayor:
                        x.knows_mayor = True
                        x.mayor_heard_from = y.name
            if self.llm_conv_enabled and self.llm.enabled:
                if effective_news:
                    self.escalation_stats["considered"] += 1
                if self._adopt_prefetch(a, b, conv):
                    if effective_news:
                        self.escalation_stats["escalated"] += 1
                elif self.llm.enabled:
                    if effective_news:
                        self.escalation_stats["escalated"] += 1
                    self._enqueue_conversation(a, b, conv, day_idx)
            return

        if self.llm.enabled:
            self._enqueue_conversation(a, b, conv, day_idx, chosen_topic=chosen_topic)
            return
        # Explicit LLM-disabled mode only; not counted as a Stanford fail-safe.
        self.relationships.bump(a.name, b.name, 0.03)
        a.memory.add(summary, kind="chat", sim_min=self.sim_min, partner=b.name)
        b.memory.add(summary, kind="chat", sim_min=self.sim_min, partner=a.name)
        self._log_feed("chat", summary, [a.name, b.name])

    # ------------------------------------------------------------------ LLM conversation choice
    def _pair_key(self, a: Agent, b: Agent) -> Tuple[str, str]:
        return (a.name, b.name) if a.name < b.name else (b.name, a.name)

    def _conv_priority(self, news: bool, first_meeting: bool, affinity: float) -> int:
        """Lower is more important: news, then first meetings, then close relationships, then small talk."""
        if news:
            return 0
        if first_meeting:
            return 1
        if affinity >= 0.35:
            return 2
        return 3





    def _count_llm_conv(self, a: Agent, b: Agent, day_idx: int) -> None:
        self.budget_stats["llm_conv_started"] += 1
        a.llm_conv_days[day_idx] = a.llm_conv_days.get(day_idx, 0) + 1
        b.llm_conv_days[day_idx] = b.llm_conv_days.get(day_idx, 0) + 1
        a.llm_pair_days[(b.name, day_idx)] = a.llm_pair_days.get((b.name, day_idx), 0) + 1
        b.llm_pair_days[(a.name, day_idx)] = b.llm_pair_days.get((a.name, day_idx), 0) + 1
        for ag in (a, b):
            for k in [k for k in ag.llm_pair_days if k[1] < day_idx]:
                del ag.llm_pair_days[k]
            for k in [k for k in ag.llm_conv_days if k < day_idx]:
                del ag.llm_conv_days[k]

    def _news_facts(self, first: Agent, topics: List[str], day_idx: int) -> List[str]:
        facts = []
        if "party" in topics:
            owner = "I'm hosting" if first.name == "Isabella Rodriguez" else "Isabella is hosting"
            day = "today" if day_idx == PARTY_DAY else "Feb 14"
            facts.append(f"{owner} a Valentine's party at Hobbs Cafe, {day} 5pm")
        if "mayor" in topics:
            facts.append("I'm running for mayor" if first.name == "Sam Moore" else "Sam Moore is running for mayor")
        return facts

    def _valid_replan_sectors(self) -> List[str]:
        return [HOME] + list(PUBLIC_HUBS)

    def _short_bio(self, ag: Agent) -> str:
        """Concise Stanford-style character summary for local Qwen3-1.7B."""
        return f"{ag.name} ({ag.age}, {ag.innate}): {ag.role}. {ag.currently[:130]}"

    def _conversation_prompt(
        self,
        first: Agent,
        second: Agent,
        kind: str,
        topics: List[str],
        day_idx: int,
        place: str,
        chosen_topic: str = "",
    ) -> str:
        """Adapted from Stanford's create_conversation_v2: both characters' bios,
        memories retrieved neutrally around the other person and situation, time,
        activities and location, with dialogue first and news/RSVP flags last."""
        a_act = first.block.activity if first.block else first.current_activity
        b_act = second.block.activity if second.block else second.current_activity
        mems_a = first.memory.retrieve(f"{second.name} {place} {a_act}", self.sim_min, top_k=2)
        mems_b = second.memory.retrieve(f"{first.name} {place} {b_act}", self.sim_min, top_k=2)
        a_mem_txt = "; ".join(clip_words(m.description, 90) for m in mems_a) or "nothing special"
        b_mem_txt = "; ".join(clip_words(m.description, 90) for m in mems_b) or "nothing special"
        rel_note = self.relationships.get_note(first.name, second.name)
        note_txt = f" Relationship note: {rel_note}." if rel_note else ""
        topic_hint = ""
        if self.legacy_diffusion and kind == "news" and topics:
            facts = self._news_facts(first, topics, day_idx)
            topic_hint = f" {first.first_name} shares: {'; '.join(facts)}."
        dt = self.current_datetime()
        return (
            f"Character 1: {self._short_bio(first)}\n"
            f"Character 2: {self._short_bio(second)}\n"
            f"Context: It is {dt.strftime('%A %b %d, %H:%M')} at {place or 'Smallville'}.{note_txt}{topic_hint}\n"
            f"{first.first_name} is {a_act}; remembers: {a_mem_txt}\n"
            f"{second.first_name} is {b_act}; remembers: {b_mem_txt}\n"
            f"What would {first.first_name} and {second.first_name} talk about now?\n"
            f"Return JSON in English: turns=[{first.first_name}'s line, {second.first_name}'s reply] "
            f"(each 1 complete sentence under 14 words, first/second person, no names/labels), "
            f"summary (1 sentence), replan_sector ('stay' unless {second.first_name} changes plans), "
            f"rel_delta (warmer/neutral/cooler), rel_note (<8 words on their relationship), "
            f"poignancy (1=mundane small talk, 5=notable chat, 8-10=major news/conflict), "
            f"mentions_party (false unless turns mention Isabella's party), "
            f"mentions_mayor (false unless turns mention mayor/election)."
        )

    @staticmethod
    def _parse_turns(res: Optional[Dict[str, Any]], first: Agent, second: Agent) -> List[Dict[str, str]]:
        turns: List[Dict[str, str]] = []
        if not res or not isinstance(res.get("turns"), list):
            return turns
        names = [x for person in (first, second) for x in (person.name, person.first_name)]
        for i, t in enumerate(res["turns"][:2]):
            explicit = ""
            if isinstance(t, dict):
                explicit = str(t.get("speaker", ""))
                t = t.get("text", "")
            line = str(t).strip().strip('"').strip()
            speaker = first if i % 2 == 0 else second
            if explicit:
                for person in (first, second):
                    if explicit in (person.name, person.first_name):
                        speaker = person
            m = re.match(r"^(" + "|".join(re.escape(x) for x in names) + r")\s*:\s*", line)
            if m:
                for person in (first, second):
                    if m.group(1) in (person.name, person.first_name):
                        speaker = person
                line = line[m.end():].strip()
            # Small models occasionally leak JSON punctuation into a spoken line.
            line = re.sub(r"""['"\u2018\u2019\u201c\u201d]?\s*[\]\}]+\.?\s*$""", "", line).strip()
            line = line.strip('"').strip()
            if len(line) >= 2 and line[0] == "'" and line[-1] == "'":
                line = line[1:-1].strip()
            elif len(line) >= 3 and line[0] in ('"', "'") and line[-2] == line[0] and line[-1] in ".!?":
                line = line[1:-2].strip() + line[-1]
            elif len(line) >= 2 and line[0] == "'" and not line.endswith("'"):
                line = line[1:].strip()
            if line.endswith(","):
                line = line[:-1].rstrip() + "."
            if line:
                turns.append({"speaker": speaker.name, "text": line})
        if len(turns) >= 2 and turns[0]["speaker"] == turns[1]["speaker"]:
            # A model may name the listener on both lines; keep it a dialogue.
            turns[1]["speaker"] = second.name if turns[0]["speaker"] == first.name else first.name
        return turns

    def _show_llm_turns(self, conv: ActiveConversation, turns: List[Dict[str, str]], now: float, waited: float) -> None:
        conv.turns = turns
        conv.source = "llm"
        conv.llm_state = "done"
        conv.realtime = True
        conv.play_at = now
        conv.line_s = self.conv_line_s
        if conv.kind == "news":
            self.conv_counts["llm_news"] += 1
        else:
            self.conv_counts["llm_smalltalk"] = self.conv_counts.get("llm_smalltalk", 0) + 1
        m = self.llm_conv_stats
        m["shown"] += 1
        m["shown_news" if conv.kind == "news" else "shown_smalltalk"] += 1
        if conv.prefetched:
            m["shown_prefetched"] += 1
        m["wait_s"] += max(0.0, waited)
        m["wait_count"] += 1

    @staticmethod
    def _dialogue_mentions(turns: List[Dict[str, str]], topic: str) -> bool:
        text = " ".join(str(t.get("text", "")) for t in turns).lower()
        if topic == "party":
            return bool(re.search(r"valentine|\bparty\b|\bparties\b", text))
        return bool(re.search(r"\bmayor|election", text))

    def _rsvp_from_dialogue(self, turns: List[Dict[str, str]], listener: Agent, teller: Agent) -> str:
        """Read the invited person's own reply: attend, decline, maybe, or none."""
        replies = [str(t.get("text", "")) for t in turns if t.get("speaker") == listener.name]
        if not replies:
            replies = [str(t.get("text", "")) for t in turns[1:]]
        text = " ".join(replies).lower().replace("’", "'")
        if re.search(
            r"\b(can't|cannot|can not|won't|will not|unable|decline|skip|not going|don't think i can|do not think i can|have to (work|study|finish)|need to (work|study|finish)|too busy)",
            text,
        ):
            return "decline"
        if re.search(r"\b(maybe|perhaps|might|not sure|unsure|let me (see|check|think)|i'll see|try to|possibly|depends)", text):
            return "maybe"
        if re.search(
            r"\b(i'll be there|i will be there|i'd love|i would love|love to|count me in|see you there|i'll come|i will come|happy to|sounds (lovely|great|fun)|yes|sure|of course|definitely|absolutely|looking forward)",
            text,
        ):
            return "attend"
        return "none"

    def _apply_llm_conversation_effects(
        self,
        conv: ActiveConversation,
        first: Agent,
        second: Agent,
        turns: List[Dict[str, str]],
        res: Dict[str, Any],
        day_idx: int,
    ) -> None:
        self._note_role("conversation", "completed")
        summary = clean_model_text(res.get("summary"))
        if not summary:
            summary = "..."
        conv.summary = summary
        raw_poig = res.get("poignancy")
        poig: Optional[int] = None
        if isinstance(raw_poig, (int, float)) and 1 <= int(raw_poig) <= 10:
            poig = int(raw_poig)

        mem_entry = (
            f"{summary} ({first.first_name}: \"{turns[0]['text']}\" / "
            f"{second.first_name}: \"{turns[1]['text']}\")"
        )
        if not self.legacy_diffusion:
            first.memory.add(mem_entry, kind="chat", sim_min=self.sim_min, importance=poig, partner=second.name, llm_scored=poig is not None)
            second.memory.add(mem_entry, kind="chat", sim_min=self.sim_min, importance=poig, partner=first.name, llm_scored=poig is not None)
            self._log_feed("chat", summary, [first.name, second.name])
        else:
            first.memory.add(mem_entry, kind="chat", sim_min=self.sim_min, importance=poig, partner=second.name)
            second.memory.add(mem_entry, kind="chat", sim_min=self.sim_min, importance=poig, partner=first.name)

        rel_delta = str(res.get("rel_delta") or "neutral").strip().lower()
        rel_note = str(res.get("rel_note") or "").strip()[:90]
        self.relationships.update_from_llm(first.name, second.name, rel_delta=rel_delta, note=rel_note)

        # Stanford reflect(): after a conversation, a planning thought
        # "For <name>'s planning: ..." is stored as a thought with high poignancy.
        pt = clean_model_text(res.get("planning_thought"))
        planning_thoughts: Dict[str, str] = {}
        if pt and pt.lower().strip(" .!") not in ("none", "nothing", "n/a") and not placeholder_text(pt) and good_text(pt, min_words=3):
            for person in (first, second):
                text = f"For {person.name}'s planning: {pt}"
                person.memory.add(text, kind="thought", sim_min=self.sim_min, importance=8, llm_scored=True)
                planning_thoughts[person.name] = pt

        if self.legacy_diffusion:
            return

        # v0.4.1: dialogue-first grounding. A model flag only counts when the spoken
        # lines actually mention the topic (preventing false-positive flag spread).
        dlg_party = self._dialogue_mentions(turns, "party")
        dlg_mayor = self._dialogue_mentions(turns, "mayor")
        mentions_party = (bool(res["mentions_party"]) and dlg_party) if "mentions_party" in res else dlg_party
        mentions_mayor = (bool(res["mentions_mayor"]) and dlg_mayor) if "mentions_mayor" in res else dlg_mayor
        rsvp = str(res.get("rsvp") or "none").strip().lower()
        if rsvp not in ("none", "attend", "decline", "maybe"):
            rsvp = "none"

        if mentions_party and (first.knows_party or second.knows_party):
            conv.kind = "news"
            if "party" not in conv.topics:
                conv.topics.append("party")
            teller = first if first.knows_party else second
            listener = second if teller is first else first
            if not listener.knows_party:
                listener.knows_party = True
                listener.party_invited_by = teller.name
            # v0.5.2: hearing about the party is stored in memory (chat memory and planning thought).
            # Whether to go is decided when the resident plans or revises the day.

        if mentions_mayor and (first.knows_mayor or second.knows_mayor):
            conv.kind = "news"
            if "mayor" not in conv.topics:
                conv.topics.append("mayor")
            teller = first if first.knows_mayor else second
            listener = second if teller is first else first
            if not listener.knows_mayor:
                listener.knows_mayor = True
                listener.mayor_heard_from = teller.name

        replan_sector = str(res.get("replan_sector") or "stay").strip()
        if replan_sector and replan_sector != "stay" and replan_sector in self._valid_replan_sectors():
            second.replan_after_chat(replan_sector, summary, self._mod(), self.maze)

        # A planning thought that mentions an event scheduled for later today leads to
        # revising the rest of the day (Stanford reaction / replanning).
        for person in (first, second):
            pt = planning_thoughts.get(person.name)
            if pt and person.name != "Isabella Rodriguez" and self._thought_has_event_later_today(pt, day_idx):
                person.replan_pending = True

    CONV_MAX_TURNS = 4  # Stanford agent_chat_v2 allows up to 8 utterances; 4 keeps Jetson compute bounded.

    def _conversation_order(self, a: Agent, b: Agent, conv: ActiveConversation) -> Tuple[Agent, Agent]:
        if conv.kind == "news":
            if a.knows_party and not b.knows_party:
                first = a
            elif b.knows_party and not a.knows_party:
                first = b
            elif a.knows_mayor and not b.knows_mayor:
                first = a
            elif b.knows_mayor and not a.knows_mayor:
                first = b
            else:
                first = a if conv.turns and conv.turns[0]["speaker"] == a.name else b
        else:
            first = a
        second = b if first is a else a
        return first, second

    def _utterance_prompt(
        self, speaker: Agent, listener: Agent, conv: ActiveConversation, chat: List[Dict[str, str]], final: bool,
    ) -> str:
        """One utterance, conditioned on the conversation so far.

        Adapted from Stanford's iterative_convo_v1 (agent_chat_v2): the speaker's
        description, memories about the listener, location, context, and the chat so far.
        """
        place = conv.sector or "Smallville"
        s_act = speaker.block.activity if speaker.block else speaker.current_activity
        l_act = listener.block.activity if listener.block else listener.current_activity
        mems = speaker.memory.retrieve(f"{listener.name} {place} {s_act}", self.sim_min, top_k=3)
        mem_txt = "; ".join(clip_words(m.description, 110) for m in mems) or "nothing special"
        rel_note = self.relationships.get_note(speaker.name, listener.name)
        note_txt = f" Relationship note: {rel_note}." if rel_note else ""
        last = conv.started_min if speaker.pair_last_chat.get(listener.name) == conv.started_min else speaker.pair_last_chat.get(listener.name)
        if last == conv.started_min:
            last = None
        dt = self.current_datetime()
        if chat:
            chat_txt = "\n".join(
                f"{self.agents[t['speaker']].first_name if t['speaker'] in self.agents else t['speaker']}: {t['text']}"
                for t in chat
            )
        else:
            chat_txt = "[The conversation has not started yet -- start it!]"
        prev_txt = ""
        if last is not None and not chat and last < conv.started_min:
            prev_txt = f" {speaker.first_name} and {listener.first_name} talked earlier ({self.sim_min - last} min ago)."
        lines = [
            f"Here is a brief description of {speaker.name}.",
            self._short_bio(speaker),
            f"Here is the memory that is in {speaker.first_name}'s head:",
            mem_txt,
            f"Current location: {place}. It is {dt.strftime('%A %b %d, %H:%M')}.{note_txt}{prev_txt}",
            f"{speaker.name} is {s_act}. {listener.name} ({listener.role}) is {l_act}.",
            f"{speaker.first_name} and {listener.first_name} are chatting. Here is their conversation so far:",
            chat_txt,
            f"Task: what should {speaker.first_name} say to {listener.first_name} next? "
            + (f"Respond directly to what {listener.first_name} just said, in your own words, without repeating it. " if chat else f"Greet {listener.first_name} or start a topic of your own. ")
            + "Say one natural spoken sentence in English, first person, without a name label.",
        ]
        if final:
            lines.append(
                "Also fill: summary (one complete English sentence about what they talked about), "
                "replan_sector ('stay' unless the listener changes plans), rel_delta (warmer/neutral/cooler), "
                "rel_note (short English phrase), poignancy (1=mundane small talk, 5=notable chat, 8-10=major news or conflict), "
                "mentions_party (true only if the conversation mentions Isabella's party), "
                "mentions_mayor (true only if it mentions the mayor or election), "
                "planning_thought (write down if there is anything from the conversation that the two of them need to "
                "remember for their planning, in a full sentence, including any date, time and location stated; "
                "otherwise write 'none')."
            )
        lines.append('Return JSON: {"utterance": "...", "end": true/false}' + (" plus those fields." if final else "."))
        return "\n".join(lines)

    @staticmethod
    def _clean_utterance(text: Any, speaker: Agent, listener: Agent) -> str:
        line = clean_model_text(text).strip('"').strip()
        names = [speaker.name, speaker.first_name, listener.name, listener.first_name]
        m = re.match(r"^(" + "|".join(re.escape(x) for x in names) + r")\s*:\s*", line)
        if m:
            line = line[m.end():].strip().strip('"').strip()
        line = re.sub(r"""['"]?\s*[\]\}]+\.?\s*$""", "", line).strip()
        if len(line) >= 2 and line[0] == line[-1] and line[0] in ('"', "'"):
            line = line[1:-1].strip()
        return line

    def _utterance_ok(self, res: Any, speaker: Agent, listener: Agent, final: bool,
                      previous: str = "") -> bool:
        if not isinstance(res, dict):
            return False
        line = self._clean_utterance(res.get("utterance"), speaker, listener)
        if not good_text(line, min_words=1):
            return False
        # A spoken line that stops without ending punctuation was cut off.
        words = re.findall(r"[A-Za-z']+", line)
        if len(words) > 2 and line[-1] not in ".!?":
            return False
        # Short cut-off lines such as "At la" or "To ad": no ending and a last word
        # that is not a word people finish a line with.
        if len(words) >= 1 and line[-1] not in ".!?" and words[-1].lower() not in _LINE_END_OK:
            return False
        if _META_LINE.search(line):
            return False
        # An echo of the other person's exact sentence is not a reply.
        if previous and norm_line(line) and norm_line(line) == norm_line(previous):
            return False
        if final:
            summary = clean_model_text(res.get("summary"))
            if not good_text(summary, min_words=3):
                return False
            # Summaries are written as a sentence; without an ending they were cut off by maxLength.
            if summary[-1] not in ".!?":
                return False
            note = clean_model_text(res.get("rel_note"))
            if note and (not is_english(note) or is_fragment(note, min_words=1)):
                return False
            pt = clean_model_text(res.get("planning_thought"))
            if pt and not placeholder_text(pt) and pt.lower() != "none":
                if not good_text(pt, min_words=3) or (len(pt.split()) > 4 and pt[-1] not in ".!?"):
                    return False
        return True

    def _legacy_turns_ok(self, res: Any, first: Agent, second: Agent) -> bool:
        turns = self._parse_turns(res, first, second)
        if len(turns) < 2 or not all(good_text(t["text"], min_words=1) for t in turns):
            return False
        return good_text(res.get("summary"), min_words=3)

    def _enqueue_utterance(self, conv: ActiveConversation, a: Agent, b: Agent) -> bool:
        first = self.agents[conv.llm_first]
        second = b if first is a else a
        chat = conv.llm_turns
        speaker = first if len(chat) % 2 == 0 else second
        listener = second if speaker is first else first
        # Metadata is requested once the reply exists, so the closing turn carries the summary.
        final = len(chat) >= 1
        schema = utterance_schema(final, self._valid_replan_sectors())
        user = self._utterance_prompt(speaker, listener, conv, chat, final)

        def on_done(res: Optional[Dict[str, Any]]) -> None:
            with self._lock:
                live = self.conversations.get(conv.conv_id)
                if live is not conv or conv.llm_state != "queued":
                    return
                if isinstance(res, dict) and isinstance(res.get("turns"), list):
                    # Whole-conversation result (legacy callers and tests).
                    self._complete_conversation(conv, first, second, self._parse_turns(res, first, second), res)
                    return
                if not isinstance(res, dict):
                    # Stanford create_conversation fail-safe after repeated invalid outputs.
                    self._fallback_conversation(conv, "failure")
                    return
                line = self._clean_utterance(res.get("utterance"), speaker, listener)
                chat.append({"speaker": speaker.name, "text": line})
                if final:
                    conv.llm_meta = dict(res)
                ended = bool(res.get("end"))
                if len(chat) >= 2 and (ended or len(chat) >= self.CONV_MAX_TURNS):
                    self._complete_conversation(conv, first, second, list(chat), conv.llm_meta or dict(res))
                    return
                if not self._enqueue_utterance(conv, a, b):
                    if self._stop or self.llm._stop:
                        return  # shutting down: not a model failure
                    self._fallback_conversation(conv, "failure")

        return self._llm_enqueue(
            agents=[a, b],
            priority=1,
            job_key=f"conv:{conv.conv_id}:{len(chat)}",
            job_type="conversation",
            system_prompt=SYSTEM_PREFIX,
            user_prompt=user,
            schema_name="utterance",
            schema=schema,
            max_tokens=280 if final else 60,
            callback=on_done,
            validator=(lambda r: (isinstance(r, dict) and isinstance(r.get("turns"), list) and self._legacy_turns_ok(r, first, second))
                       or self._utterance_ok(r, speaker, listener, final, chat[-1]["text"] if chat else "")),
        )

    def _complete_conversation(
        self, conv: ActiveConversation, first: Agent, second: Agent,
        turns: List[Dict[str, str]], res: Dict[str, Any],
    ) -> None:
        now = time.monotonic()
        if len(turns) >= 2 and isinstance(res, dict):
            self._apply_llm_conversation_effects(conv, first, second, turns, res, self._day())
            self._show_llm_turns(conv, turns, now, now - conv.requested_at)
        else:
            self._fallback_conversation(conv, "failure")

    def _enqueue_conversation(
        self,
        a: Agent,
        b: Agent,
        conv: ActiveConversation,
        day_idx: int,
        count: bool = True,
        chosen_topic: str = "",
    ) -> bool:
        first, second = self._conversation_order(a, b, conv)
        conv.llm_kind = conv.kind
        conv.llm_first = first.name
        conv.llm_turns = []
        conv.llm_meta = {}
        self._note_role("conversation", "attempted")

        conv.realtime = True
        conv.requested_at = time.monotonic()
        conv.line_s = self.conv_line_s
        conv.llm_state = "queued"

        ok = self._enqueue_utterance(conv, a, b)
        if not ok:
            return False
        if count:
            self._count_llm_conv(a, b, day_idx)
        return True

    # ------------------------------------------------------------------ prefetch
    def _future_close(self, a: Agent, b: Agent, horizon: int) -> bool:
        """True if a and b come within chatting distance within `horizon` sim-minutes,
        following their current paths (each moves up to 3 tiles per sim-minute)."""
        pa, pb = a.tile, b.tile
        ia = ib = 0
        for _ in range(max(1, horizon)):
            for _step in range(3):
                if ia < len(a.path):
                    pa = a.path[ia]
                    ia += 1
            for _step in range(3):
                if ib < len(b.path):
                    pb = b.path[ib]
                    ib += 1
            d = abs(pa[0] - pb[0]) + abs(pa[1] - pb[1])
            if d <= 6:
                return True
            if ia >= len(a.path) and ib >= len(b.path):
                break
        return False

    def _maybe_prefetch(self, day_idx: int) -> None:
        if not self.llm.check_health():
            return
        # Keep at most one unused prefetch, and only start one when a slot is free.
        if any(pf.conv_id is None and pf.state in ("queued", "ready") for pf in self.prefetches.values()):
            return
        if not self._gpu_idle() or not self._budget_available():
            return
        if any(c.realtime and c.llm_state == "queued" for c in self.conversations.values()):
            return
        lat = self._llm_latency()
        speed = max(0.5, float(self.speed or 1.0))
        horizon = int(max(3, min(40, lat * speed * 1.3)))
        free = [
            self.agents[n] for n in self.agent_order
            if self.agents[n].chat_partner is None and not self.agents[n].asleep
        ]
        best = None
        for i in range(len(free)):
            a = free[i]
            for j in range(i + 1, len(free)):
                b = free[j]
                if self._pair_key(a, b) in self.prefetches:
                    continue
                last = a.pair_last_chat.get(b.name)
                if last is not None and self.sim_min - last < self.chat_cooldown:
                    continue
                dist = abs(a.tile[0] - b.tile[0]) + abs(a.tile[1] - b.tile[1])
                if dist > 6 + 3 * horizon or not (a.path or b.path):
                    continue
                if not self._future_close(a, b, horizon):
                    continue
                topics = self._news_between(a, b)
                first_meeting = b.name not in a.met
                pr = self._conv_priority(bool(topics), first_meeting, self.relationships.get(a.name, b.name))
                cand = (pr, dist, a, b, topics)
                if best is None or cand[:2] < best[:2]:
                    best = cand
        if best is None:
            return
        _pr, _d, a, b, topics = best
        if not self._take_budget():
            return
        self._start_prefetch(a, b, topics, day_idx)

    def _start_prefetch(self, a: Agent, b: Agent, topics: List[str], day_idx: int) -> None:
        # News is only shared with a small probability at the meeting, so a news
        # pre-fetch would usually be wasted. Pre-fetch small talk; if the meeting
        # turns out to share news, the news reply is requested live instead.
        kind = "smalltalk"
        topics = []
        first = a
        second = b if first is a else a
        pf = Prefetch(
            pair=self._pair_key(a, b),
            kind=kind,
            topics=list(topics),
            first=first.name,
            second=second.name,
            created_min=self.sim_min,
            requested_at=time.monotonic(),
            day_idx=day_idx,
        )
        self.prefetches[pf.pair] = pf
        user = self._conversation_prompt(first, second, kind, topics, day_idx, a.current_sector)

        def on_done(res: Optional[Dict[str, Any]]) -> None:
            with self._lock:
                if self.prefetches.get(pf.pair) is not pf:
                    return
                turns = self._parse_turns(res, first, second)
                now = time.monotonic()
                if len(turns) >= 2:
                    pf.turns = turns
                    pf.state = "ready"
                    pf.ready_at = now
                else:
                    pf.state = "failed"
                if pf.conv_id is not None:
                    conv = self.conversations.get(pf.conv_id)
                    if conv is not None and conv.llm_state == "queued":
                        if pf.state == "ready" and now - conv.requested_at < float('inf'):
                            self._show_llm_turns(conv, turns, now, now - conv.requested_at)
                        else:
                            self._fallback_conversation(conv, "failure")
                        self.prefetches.pop(pf.pair, None)

        def on_drop(_reason: str) -> None:
            with self._lock:
                if self.prefetches.get(pf.pair) is not pf:
                    return
                pf.state = "failed"
                if pf.conv_id is not None:
                    conv = self.conversations.get(pf.conv_id)
                    if conv is not None:
                        self._fallback_conversation(conv, "failure")
                    self.prefetches.pop(pf.pair, None)

        def is_stale() -> bool:
            if self.prefetches.get(pf.pair) is not pf:
                return True
            if pf.conv_id is not None:
                conv = self.conversations.get(pf.conv_id)
                return conv is None or conv.llm_state != "queued" or time.monotonic() - conv.requested_at >= float('inf')
            return time.monotonic() - pf.requested_at > self.prefetch_ttl_s

        ok = self.llm.enqueue(
            priority=2,
            job_key=f"prefetch:{pf.pair[0]}:{pf.pair[1]}:{self.sim_min}",
            job_type="conversation",
            system_prompt=SYSTEM_PREFIX,
            user_prompt=user,
            schema_name="conversation",
            schema=CONVERSATION_SCHEMA,
            max_tokens=72,
            callback=on_done,
            stale=is_stale,
            on_drop=on_drop,
        )
        if ok:
            self.budget_stats["prefetch_started"] += 1
        else:
            self.prefetches.pop(pf.pair, None)


    def _adopt_prefetch(self, a: Agent, b: Agent, conv: ActiveConversation) -> bool:
        """Use a pre-fetched reply for this conversation if it matches. Returns True if handled."""
        pf = self.prefetches.get(self._pair_key(a, b))
        if pf is None or pf.conv_id is not None:
            return False
        compatible = pf.kind == conv.kind and (conv.kind != "news" or set(pf.topics) == set(conv.topics))
        if not compatible or pf.state == "failed":
            self.prefetches.pop(pf.pair, None)
            self.budget_stats["prefetch_wasted"] += 1
            return False
        now = time.monotonic()
        conv.prefetched = True
        conv.llm_kind = pf.kind
        self.budget_stats["prefetch_used"] += 1
        self._count_llm_conv(a, b, self._day())
        if pf.state == "ready" and pf.turns:
            self.prefetches.pop(pf.pair, None)
            self._show_llm_turns(conv, pf.turns, now, 0.0)
            return True
        # Still being generated: keep the pair talking until it lands.
        pf.conv_id = conv.conv_id
        conv.realtime = True
        conv.requested_at = now
        conv.line_s = self.conv_line_s
        conv.llm_state = "queued"
        return True

    def _expire_prefetches(self, now: float) -> None:
        return

    # ------------------------------------------------------------------ daily plans (Stanford long-term planning)
    def _maybe_request_intents(self, day_idx: int, mod: int) -> None:
        pending = [
            self.agents[n] for n in self.agent_order
            if self.agents[n].intent_requested_day != day_idx
            and self.agents[n].plan_day == day_idx
            and self.agents[n].chat_partner is None
            and not self.agents[n].wait_jobs
        ]
        if pending:
            if self._queue_full_for_new_work():
                return
            # At most one batch per tick keeps embeddings from making a long tick.
            self._enqueue_intent_batch(pending[: self.plan_batch], day_idx)
            return
        self._maybe_request_replans(day_idx, mod)

    def _planning_memories(self, ag: Agent, day_idx: int) -> List[str]:
        """Retrieved memories for planning, as in Stanford revise_identity / new_retrieve.

        Focal points: the resident's plan for the day and important recent events.
        Story memories (the party, the mayoral run) are kept by the memory stream, so
        they can be retrieved when relevant; nothing tells the resident what to do.
        """
        dt = self.current_datetime()
        date_s = dt.strftime("%A %B %d")
        out: List[str] = []
        seen = set()
        for query in (f"{ag.name}'s plan for {date_s}", f"Important recent events for {ag.name}'s life"):
            for m in ag.memory.retrieve(query, self.sim_min, top_k=3):
                if m.node_id in seen:
                    continue
                seen.add(m.node_id)
                out.append(m.description)
        # Planning thoughts written after conversations ("For X's planning: ...") are
        # what Stanford's retrieval brings back for the next plan; keep the latest ones.
        thoughts = [n for n in ag.memory.nodes if n.kind == "thought" and n.description.startswith(f"For {ag.name}'s planning:")]
        for n in thoughts[-2:]:
            if n.node_id not in seen:
                seen.add(n.node_id)
                out.append(n.description)
        return out[:7]

    def _routine_text(self, ag: Agent) -> str:
        rows = []
        for b in ag.daily_plan:
            if b.activity == "sleeping":
                continue
            h, m = divmod(b.start_min, 60)
            rows.append(f"{h:02d}:{m:02d} {b.activity} at {b.sector}")
        return "; ".join(rows)

    def _plan_prompt(self, batch: List[Agent], day_idx: int) -> str:
        """Adapted from Stanford daily_planning_v6 (broad-strokes plan with times).

        Identity, lifestyle, the usual routine, and the statements retrieved from
        memory (including planning thoughts written after conversations).
        """
        dt = self.current_datetime()
        date_s = dt.strftime("%A %B %d")
        valid_sectors = [HOME] + list(PUBLIC_HUBS)
        parts = []
        for k, ag in enumerate(batch, 1):
            mems = self._planning_memories(ag, day_idx)
            mem_s = "\n".join(f"- {clip_words(m, 260)}" for m in mems) or "- nothing in particular"
            parts.append(
                f"Resident {k}:\n"
                f"Name: {ag.name} (age: {ag.age})\n"
                f"Innate traits: {ag.innate}\n"
                f"{ag.learned}\n"
                f"{ag.currently}\n"
                f"Lifestyle: {ag.lifestyle}\n"
                f"{ag.name}'s usual routine: {self._routine_text(ag)}\n\n"
                f"Statements {ag.first_name} remembers:\n{mem_s}"
            )
        return (
            "\n\n".join(parts)
            + f"\n\nToday is {date_s}. Here is each resident's plan today in broad-strokes (with the time of the day, "
            "e.g., have lunch at 12:00 pm, watch TV from 7 to 8 pm). If there is any scheduling information in the "
            "statements, be as specific as possible (include date, time, and location if stated in the statement).\n"
            "For each resident in order, give wake_hour (6-9), intent (a short phrase describing what the resident "
            "wants to do today), and 4 to 6 blocks in time order. Each block has hour (7-21), sector (the place where "
            f"it happens: {valid_sectors}; use @home only when it happens at the resident's own home), and activity "
            "(a complete phrase)."
        )

    def _thought_has_event_later_today(self, text: str, day_idx: int) -> bool:
        """True if a planning thought mentions a time-specific event later today."""
        low = text.lower()
        mod = self._mod()
        today_words = ("today", "tonight", "this afternoon", "this evening", "later")
        tomorrow = "tomorrow" in low
        day_is_today = any(w in low for w in today_words) or not tomorrow
        if tomorrow and not any(w in low for w in today_words):
            return False
        if day_idx < PARTY_DAY and re.search(r"tuesday|feb(ruary)?\.? 14|valentine", low) and not any(w in low for w in today_words):
            # The party is on Tuesday; on Monday it is not later today.
            return False
        times = []
        for m in re.finditer(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)", low):
            h = int(m.group(1)) % 12
            if m.group(3).startswith("p"):
                h += 12
            times.append(h * 60 + int(m.group(2) or 0))
        for m in re.finditer(r"\b(\d{1,2}):(\d{2})\b(?!\s*(am|pm))", low):
            times.append(int(m.group(1)) * 60 + int(m.group(2)))
        if times:
            return day_is_today and any(t > mod for t in times)
        # No clock time: an event named for this evening still counts.
        if any(w in low for w in ("tonight", "this evening", "this afternoon")) and mod < 19 * 60:
            return True
        return False

    def _record_party_plan(self, ag: Agent, day_idx: int) -> None:
        if day_idx != PARTY_DAY or ag.name == "Isabella Rodriguez":
            return
        planned = ag.plan_has_party()
        if planned and not ag.party_planned:
            ag.memory.add(
                f"{ag.name}'s plan for Tuesday February 14 includes Hobbs Cafe in the evening.",
                "thought", self.sim_min, importance=5,
            )
        ag.party_planned = planned
        ag.party_rsvp = "attend" if planned else ("decline" if ag.knows_party else "none")

    def _enqueue_intent_batch(self, batch: List[Agent], day_idx: int) -> None:
        valid_sectors = [HOME] + list(PUBLIC_HUBS)
        user = self._plan_prompt(batch, day_idx)
        names = [ag.name for ag in batch]
        schema = daily_plan_batch_schema(len(batch), valid_sectors)
        self._note_role("daily_intent", "attempted")

        original_agents = list(batch)

        def on_done(res: Optional[Dict[str, Any]]) -> None:
            with self._lock:
                if not isinstance(res, dict):
                    # Stanford daily_plan fail-safe after repeated invalid outputs.
                    self._note_role("daily_intent", "fallbacks")
                    for ag in original_agents:
                        ag.intent = "read a book from 8:00 am to 12:00 pm"
                        ag.intent_day = day_idx
                        ag.apply_wake_hour(8)
                        self._record_party_plan(ag, day_idx)
                    return
                plans = res.get("plans")
                legacy_intents = res.get("intents")
                if isinstance(plans, list):
                    self._note_role("daily_intent", "completed")
                    for ag_name, item in zip(names, plans):
                        ag = self.agents.get(ag_name)
                        if ag is None or ag.plan_day != day_idx or not isinstance(item, dict):
                            continue
                        txt = str(item.get("intent") or "").strip()
                        txt = re.sub(r"^\d+[.)]\s*", "", txt).replace(ag.name + ":", "").strip()[:140]
                        blocks = item.get("blocks") if isinstance(item.get("blocks"), list) else []
                        if txt:
                            ag.intent = txt
                            ag.intent_day = day_idx
                        wh = item.get("wake_hour")
                        if isinstance(wh, int):
                            ag.apply_wake_hour(wh)
                        if blocks:
                            ag.apply_plan_blocks(blocks, self.maze, not_before=0, source="llm_plan")
                        elif "override_hour" in item:
                            # Legacy single override (older callers and tests).
                            oh = item.get("override_hour")
                            os_sec = str(item.get("override_sector") or "none").strip()
                            os_act = str(item.get("override_activity") or "").strip()
                            if isinstance(oh, int) and oh > 0 and os_sec != "none" and not placeholder_text(os_act):
                                ag.apply_plan_blocks([{"hour": oh, "sector": os_sec, "activity": os_act or f"spending time at {os_sec}"}], self.maze)
                        ag.replan_pending = False
                        self._record_party_plan(ag, day_idx)
                        plan_s = "; ".join(
                            f"{b.start_min // 60:02d}:{b.start_min % 60:02d} {b.activity} at {b.sector}"
                            for b in ag.daily_plan if b.activity != "sleeping"
                        )
                        ag.memory.add(
                            f"This is {ag.name}'s plan for {self.current_datetime().strftime('%A %B %d')}: {plan_s}.",
                            "thought", self.sim_min, importance=5,
                        )
                        if ag.chat_partner is None and not ag.wait_jobs:
                            self._apply_block(ag, day_idx, self._mod(), force=True)
                elif isinstance(legacy_intents, list):
                    self._note_role("daily_intent", "completed")
                    for ag_name, intent in zip(names, legacy_intents):
                        ag = self.agents.get(ag_name)
                        if ag is None or ag.plan_day != day_idx:
                            continue
                        txt = str(intent).strip()
                        txt = re.sub(r"^\d+[.)]\s*", "", txt).replace(ag.name + ":", "").strip()[:140]
                        if txt:
                            ag.intent = txt
                            ag.intent_day = day_idx
                            ag.memory.add(f"{ag.name}'s intention for today: {txt}", "thought", self.sim_min, importance=5)
                else:
                    self._note_role("daily_intent", "fallbacks")

        def on_drop(_reason: str) -> None:
            with self._lock:
                self._note_role("daily_intent", "fallbacks")
                for ag_name in names:
                    ag = self.agents.get(ag_name)
                    if ag is not None and ag.intent_requested_day == day_idx and ag.intent_day != day_idx:
                        ag.intent_requested_day = -1

        ok = self._llm_enqueue(agents=list(batch),
            priority=3,
            job_key=f"intent:{day_idx}:{names[0]}",
            job_type="daily_intent",
            system_prompt=SYSTEM_PREFIX,
            user_prompt=user,
            schema_name="daily_plans",
            schema=schema,
            max_tokens=60 + 260 * len(batch),
            validator=self._intent_result_ok,
            callback=on_done,
                    )
        if ok:
            self.intent_batches += 1
            if self.llm_adaptive:

                self._budget_tokens = max(0.0, self._budget_tokens - 0.5)
            for ag in batch:
                ag.intent_requested_day = day_idx

    def _maybe_request_replans(self, day_idx: int, mod: int) -> None:
        """Revise the rest of the day for residents who talked about something to plan for."""
        cands = [
            self.agents[n] for n in self.agent_order
            if self.agents[n].replan_pending
            and not (self.agents[n].replan_day == day_idx and self.agents[n].replans_today >= 2)
            and self.agents[n].plan_day == day_idx
            and self.agents[n].intent_requested_day == day_idx
            and "daily_intent" not in self.agents[n].wait_jobs.values()
            and self.agents[n].chat_partner is None
            and not self.agents[n].wait_jobs
        ]
        if not cands or self._queue_full_for_new_work():
            return
        self._enqueue_replan(cands[0], day_idx, mod)

    def _enqueue_replan(self, ag: Agent, day_idx: int, mod: int) -> None:
        """Adapted from Stanford new_decomp_schedule and planning_thought_on_convo."""
        ag.replan_pending = False
        if ag.replan_day != day_idx:
            ag.replan_day = day_idx
            ag.replans_today = 0
        ag.replans_today += 1
        dt = self.current_datetime()
        valid_sectors = [HOME] + list(PUBLIC_HUBS)
        remaining = []
        for b in ag.daily_plan:
            if b.start_min >= mod - 60 and b.activity != "sleeping":
                remaining.append(f"{b.start_min // 60:02d}:{b.start_min % 60:02d} {b.activity} at {b.sector}")
        mems = self._planning_memories(ag, day_idx)
        mem_s = "\n".join(f"- {clip_words(m, 260)}" for m in mems) or "- nothing in particular"
        user = (
            f"{self._short_bio(ag)}\n"
            f"In general, {ag.lifestyle}\n"
            f"Today is {dt.strftime('%A %B %d')}. It is {dt.strftime('%H:%M')}.\n"
            f"Here is {ag.first_name}'s planned schedule for the rest of today:\n" + "; ".join(remaining) + "\n"
            f"Statements {ag.first_name} remembers:\n{mem_s}\n\n"
            f"Write down if there is anything from these statements that {ag.first_name} needs to remember for "
            f"{ag.first_name}'s planning, and revise {ag.first_name}'s schedule for the rest of today accordingly. "
            f"If there is any scheduling information, be as specific as possible (include date, time, and location if "
            f"stated in the statement). Give the revised schedule as blocks: hour (7-21, later than now), sector, "
            f"and activity (a complete phrase). Keep what does not need to change."
        )
        name = ag.name
        self._note_role("replan", "attempted")

        def on_done(res: Optional[Dict[str, Any]]) -> None:
            with self._lock:
                a = self.agents.get(name)
                if a is None or a.plan_day != day_idx:
                    return
                if not isinstance(res, dict) or not isinstance(res.get("blocks"), list):
                    # Stanford new_decomp_schedule keeps the remaining plan when generation fails.
                    self._note_role("replan", "fallbacks")
                    return
                self._note_role("replan", "completed")
                a.apply_plan_blocks(res["blocks"], self.maze, not_before=self._mod() + 1, source="llm_replan")
                self._record_party_plan(a, day_idx)
                if a.chat_partner is None and not a.wait_jobs:
                    self._apply_block(a, day_idx, self._mod(), force=True)

        self._llm_enqueue(
            agents=[ag],
            priority=3,
            job_key=f"replan:{day_idx}:{name}:{ag.replans_today}",
            job_type="replan",
            system_prompt=SYSTEM_PREFIX,
            user_prompt=user,
            schema_name="replan",
            schema=replan_schema(valid_sectors),
            max_tokens=300,
            validator=self._replan_result_ok,
            callback=on_done,
        )

    def _maybe_request_destinations(self, day_idx: int, mod: int) -> None:
        cands: List[Tuple[Agent, int]] = []
        for name in self.agent_order:
            ag = self.agents[name]
            blk = ag.dest_waiting
            if blk is None or "destination" in ag.wait_jobs.values():
                continue
            # Let this resident finish its daily plan first.
            if ag.intent_requested_day != ag.plan_day or "daily_intent" in ag.wait_jobs.values():
                continue
            idx = next((i for i, b in enumerate(ag.daily_plan) if b is blk), -1)
            if idx < 0:
                ag.dest_waiting = None
                self._apply_block(ag, ag.plan_day, mod, force=True)
                continue
            cands.append((ag, idx))
            if len(cands) >= self.intent_batch:
                break
        if cands and self._queue_full_for_new_work():
            return
        if cands:
            slot = day_idx * 24 + mod // 60
            self._dest_last_slot = slot
            self._enqueue_destination_batch(cands, day_idx, slot)

    def _enqueue_destination_batch(self, batch: List[Tuple[Agent, int]], day_idx: int, slot: int) -> None:
        valid_sectors = [HOME] + list(PUBLIC_HUBS)
        valid_arenas = ["any", "cafe", "common room", "park", "library", "bar", "store", "home"]
        ag_names = [ag.name for ag, _ in batch]
        lines = []
        for k, (ag, bidx) in enumerate(batch, 1):
            blk = ag.daily_plan[bidx]
            mems = ag.memory.retrieve(f"{ag.name} {ag.intent} plans", self.sim_min, top_k=2)
            mem_s = "; ".join(clip_words(m.description, 60) for m in mems)
            lines.append(
                f"{k}. {ag.name} ({ag.role}), intent='{ag.intent[:45]}', default={blk.sector}/{blk.activity[:60]} | mem: {mem_s}"
            )
        user = (
            "Task -- choose an appropriate area from the area options for a task at hand.\n"
            "* Stay in the current area if the activity can be done there. Only go out if the activity needs to take place in another place.\n"
            f"* Must be one of the area options, verbatim: {valid_sectors}.\n"
            "For each resident, give the sector, the arena, and a short activity (<8 words).\n"
            + "\n".join(lines)
        )
        schema = destination_batch_schema(ag_names, valid_sectors, valid_arenas)
        idx_map = {ag.name: bidx for ag, bidx in batch}
        self._note_role("destination", "attempted")

        blocks = {ag.name: (ag, ag.daily_plan[bidx]) for ag, bidx in batch}
        generation = self._generation

        def on_done(res: Optional[Dict[str, Any]]) -> None:
            with self._lock:
                if generation != self._generation:
                    return
                failed = not res or not isinstance(res.get("choices"), list)
                self._note_role("destination", "fallbacks" if failed else "completed")
                choices = {} if failed else {
                    str(ch.get("agent")): ch for ch in res["choices"] if isinstance(ch, dict)
                }
                for aname, (ag, blk) in blocks.items():
                    ch = choices.get(aname)
                    if ch is None:
                        # Stanford action_sector / action_arena fail-safe: "kitchen".
                        home_kitchen = next(
                            (ar for (se, ar) in self.maze.arena_tiles
                             if se == ag.home_sector and ar.lower() == "kitchen"), None
                        )
                        if home_kitchen is not None:
                            sec, arn = ag.home_sector, home_kitchen
                        else:
                            kitchen = next(
                                ((se, ar) for (se, ar) in self.maze.arena_tiles if ar.lower() == "kitchen"),
                                (ag.home_sector, "kitchen"),
                            )
                            sec, arn = kitchen
                        blk.sector, blk.arena = sec, arn
                        blk.source = "fail_safe"
                    else:
                        sec_raw = str(ch["sector"]).strip()
                        sec = ag.home_sector if sec_raw == HOME else self.maze.resolve_sector(sec_raw)
                        arn_raw = str(ch.get("arena") or "any").strip()
                        arn = ag.home_arena if sec_raw == HOME else (None if arn_raw == "any" else arn_raw)
                        act = str(ch.get("activity") or blk.activity).strip()
                        blk.sector = sec
                        blk.arena = arn
                        blk.activity = act or blk.activity
                        blk.source = "llm_dest"
                    if ag.dest_waiting is blk:
                        ag.dest_waiting = None
                    for i, b in enumerate(ag.daily_plan):
                        if b is blk:
                            ag.dest_routed_blocks.add((day_idx, i))
                            break
                    if ag.chat_partner is None:
                        self._apply_block(ag, ag.plan_day, self._mod(), force=True)

        ok = self._llm_enqueue(agents=[ag for ag, _ in batch],
            priority=3,
            job_key=f"dest:{day_idx}:{slot}:{ag_names[0]}",
            job_type="destination",
            system_prompt=SYSTEM_PREFIX,
            user_prompt=user,
            schema_name="destinations",
            schema=schema,
            max_tokens=30 + 45 * len(batch),
            validator=self._destination_result_ok,
            callback=on_done,
        )

    def _queue_poignancy(self, agent_name: str, node_id: int, text: str) -> None:
        self._poignancy_buffer.append((agent_name, node_id, text[:110]))

    def _maybe_request_poignancy(self) -> None:
        if not self._poignancy_buffer or not self.llm.enabled:
            return
        if self._queue_full_for_new_work():
            return
        size = 12 if self.agent_count > 12 else 6
        batch = self._poignancy_buffer[:size]
        del self._poignancy_buffer[:size]
        # Memory ids are per resident; use batch positions to identify every entry.
        ids = list(range(1, len(batch) + 1))
        lines = [f"{i}: {txt}" for i, (_, _, txt) in zip(ids, batch)]
        user = (
            "On the scale of 1 to 10, where 1 is purely mundane (e.g., routine morning greetings) and 10 is "
            "extremely poignant (e.g., a conversation about breaking up, a fight), rate the likely poignancy of "
            "each memory for the resident who has it. Return JSON scores with each id.\n" + "\n".join(lines)
        )
        schema = poignancy_batch_schema(ids)
        self._note_role("poignancy", "attempted")

        def on_done(res: Optional[Dict[str, Any]]) -> None:
            with self._lock:
                valid = bool(res) and isinstance(res.get("scores"), list)
                self._note_role("poignancy", "completed" if valid else "fallbacks")
                scores = {item.get("id"): item.get("score") for item in res["scores"]
                          if isinstance(item, dict)} if valid else {}
                for i, (aname, nid, _) in zip(ids, batch):
                    sc = scores.get(i)
                    if not isinstance(sc, int):
                        sc = 4  # Stanford event/chat/thought poignancy fail-safe.
                    ag = self.agents.get(aname)
                    if ag:
                        ag.memory.update_importance(nid, sc)

        ok = self._llm_enqueue(
            agents=[self.agents[n] for n in dict.fromkeys(x[0] for x in batch) if n in self.agents],
            priority=4,
            job_key=f"poig:{ids[0]}:{ids[-1]}",
            job_type="poignancy",
            system_prompt=SYSTEM_PREFIX,
            user_prompt=user,
            schema_name="poignancy",
            schema=schema,
            max_tokens=20 + 20 * len(batch),
            callback=on_done,
        )
        if not ok:
            self._poignancy_buffer[0:0] = batch

    def _maybe_resolve_rsvps(self, day_idx: int, mod: int) -> None:
        """Removed in v0.5.2: Stanford has no RSVP step. Party attendance comes from planning."""
        return

    def _maybe_midday_reflection(self, day_idx: int, mod: int) -> None:
        if not self.llm.enabled:
            return
        for name in self.agent_order:
            ag = self.agents[name]
            if ag.memory.should_reflect(150) and ag.memory.nodes:
                state = self.__dict__.get("_reflection_work")
                queued = [x[0] for x in self.__dict__.get("_midday_reflection_jobs", [])]
                if state is not None:
                    queued += [x[0] for x in state["backlog"]]
                if any(x is ag for x in queued) or "reflection" in ag.wait_jobs.values():
                    continue
                ag.midday_reflected_day = day_idx
                ag.memory.reset_importance_accumulator()
                self.__dict__.setdefault("_midday_reflection_jobs", []).append((ag, day_idx))

    # ------------------------------------------------------------------ reflection (code)
    def _drain_reflections(self, day_idx: int) -> None:
        pending = self.__dict__.setdefault("_pending_reflections", [])
        pending[:] = [x for x in pending if self.agents.get(x[0].name) is x[0]]
        if not pending or not self.llm.enabled:
            return
        if self._queue_full_for_new_work():
            return
        ag, day, bits = pending[0]
        if self._enqueue_reflection(ag, day, bits):
            pending.pop(0)
            self.budget_stats["reflect_llm"] += 1

    def _reflection_snapshot(self, ag: Agent, day_idx: int) -> Optional[Dict[str, Any]]:
        today = [n for n in ag.memory.nodes if n.created_min > self.sim_min - 16 * 60 and n.kind != "thought"]
        if len(today) < 2 and self.llm.enabled:
            today = [n for n in ag.memory.nodes if n.kind != "thought"][-4:] or list(ag.memory.nodes[-2:])
        if not today or (len(today) < 2 and not self.llm.enabled):
            return None
        return {
            "today": today,
            "first_name": ag.first_name,
            "name_parts": {w.lower() for n in self.agent_order for w in n.split()},
            "intent": ag.intent if ag.intent_day == day_idx and ag.intent else "",
        }

    def _compute_reflection(self, snap: Dict[str, Any]) -> Dict[str, Any]:
        """Embedding-heavy part of a reflection. Does not change simulation state."""
        top = central_memories(snap["today"], top_k=2)
        bits = [n.description.rstrip(".") for n in top]
        topics = keywords(bits, self.embedder, top_k=6) if bits else []
        topics = [t for t in topics if t not in snap["name_parts"] and t not in ("talk", "small", "made", "told")][:3]
        insight = f"Looking back on today, {snap['first_name']} keeps thinking about: " + "; ".join(bits) + "."
        if topics:
            insight += " Themes: " + ", ".join(topics) + "."
        if snap["intent"]:
            insight += f" Tomorrow: {snap['intent'].rstrip('.')}."
        insight = insight[:260]
        # Warm the embedding cache so storing the memory does no inference on the tick.
        self.embedder.embed(insight.strip())
        return {"insight": insight, "bits": bits}

    def _reflection_worker(self, jobs: "queue.Queue", results: "queue.Queue") -> None:
        while True:
            job = jobs.get()
            if job is None or self._stop:
                return
            ag, day_idx, snap = job
            try:
                result = self._compute_reflection(snap)
            except Exception as exc:
                print(f"Reflection failed for {ag.name}: {exc}", flush=True)
                result = None
            results.put((ag, day_idx, result))

    def _nightly_reflection_tick(self, day_idx: int, mod: int, evening_enqueue: bool = True) -> None:
        state = self.__dict__.get("_reflection_work")
        evening = evening_enqueue and mod >= 21 * 60 + 30
        if state is None:
            if not evening and not self.__dict__.get("_midday_reflection_jobs"):
                return
            state = {"backlog": [], "jobs": queue.Queue(), "results": queue.Queue(),
                     "thread": None, "inflight": False}
            self._reflection_work = state
        # v0.4.1: midday reflections are computed on the same background thread.
        midday = self.__dict__.get("_midday_reflection_jobs")
        if midday:
            state["backlog"].extend(midday)
            midday.clear()

        if evening:
            for name in self.agent_order:
                ag = self.agents[name]
                if ag.reflected_day != day_idx:
                    ag.reflected_day = day_idx
                    state["backlog"].append((ag, day_idx))

        # Apply at most one completed background result per tick.
        try:
            ag, day, result = state["results"].get_nowait()
        except queue.Empty:
            pass
        else:
            state["inflight"] = False
            if self.agents.get(ag.name) is ag:
                if result is None:
                    bits = [n.description for n in ag.memory.nodes[-2:]]
                    result = {"insight": "", "bits": bits}
                self._apply_reflection(ag, day, result)

        if state["inflight"] or not state["backlog"]:
            return

        # Skip residents that were removed by a reset or have too little to reflect on.
        skipped = 0
        while state["backlog"] and skipped < 3:
            ag, day = state["backlog"].pop(0)
            if self.agents.get(ag.name) is not ag:
                skipped += 1
                continue
            snap = self._reflection_snapshot(ag, day)
            if snap is None:
                skipped += 1
                continue
            if self._ticker_thread is not None and not self._stop:
                if state["thread"] is None:
                    t = threading.Thread(
                        target=self._reflection_worker,
                        args=(state["jobs"], state["results"]),
                        name="nightly-reflection", daemon=True,
                    )
                    state["thread"] = t
                    t.start()
                state["inflight"] = True
                state["jobs"].put((ag, day, snap))
            else:
                self._apply_reflection(ag, day, self._compute_reflection(snap))
            break

    def _reflect(self, ag: Agent, day_idx: int) -> None:
        """Synchronous reflection for direct callers; the tick uses the spread/background path."""
        snap = self._reflection_snapshot(ag, day_idx)
        if snap is not None:
            self._apply_reflection(ag, day_idx, self._compute_reflection(snap))

    def _apply_reflection(self, ag: Agent, day_idx: int, result: Dict[str, Any]) -> None:
        bits = result["bits"]
        if not self.llm.enabled:
            # Explicit LLM-disabled mode only.
            ag.memory.add(result["insight"], "thought", self.sim_min, importance=6)
            ag.memory.reset_importance_accumulator()
            self._log_feed("thought", f"{ag.first_name} reflected on the day.", [ag.name])
            return
        self.__dict__.setdefault("_pending_reflections", []).append((ag, day_idx, bits))
        self._drain_reflections(day_idx)

    def _enqueue_reflection(self, ag: Agent, day_idx: int, bits: List[str]) -> bool:
        user = (
            f"{ag.name} ({ag.role}) reflects on the day. Key moments: {'; '.join(b[:90] for b in bits)}.\n"
            f"Write one short first-person insight under 20 words."
        )
        self._note_role("reflection", "attempted")

        def on_done(res: Optional[Dict[str, Any]]) -> None:
            valid = bool(res and isinstance(res.get("insight"), str) and res["insight"].strip())
            # Stanford insight_and_guidance fail-safe.
            insight = clean_model_text(res["insight"]) if valid else "I am hungry"
            self.embedder.embed(insight.strip())
            with self._lock:
                self._note_role("reflection", "completed" if valid else "fallbacks")
                if self.agents.get(ag.name) is ag:
                    ag.memory.add(insight, "thought", self.sim_min)
                    ag.memory.reset_importance_accumulator()
                    self._log_feed("thought", f"{ag.first_name} reflected on the day.", [ag.name])

        return bool(self._llm_enqueue(
            agents=[ag],
            priority=4,
            job_key=f"reflect:{ag.name}:{day_idx}",
            job_type="reflection",
            system_prompt=SYSTEM_PREFIX,
            user_prompt=user,
            schema_name="reflection",
            schema=REFLECTION_SCHEMA,
            max_tokens=60,
            validator=self._reflection_result_ok,
            callback=on_done,
        ))

    # ------------------------------------------------------------------ player actions
    def whisper(self, agent_name: str, text: str) -> Dict[str, Any]:
        with self._lock:
            ag = self.agents.get(agent_name)
            if not ag:
                return {"ok": False, "error": "agent not found"}
            clean = text.strip()[:220]
            if not clean:
                return {"ok": False, "error": "empty whisper"}
            ag.memory.add(clean, kind="event", sim_min=self.sim_min, importance=9)
            low = clean.lower()
            if "valentine" in low and "party" in low and not ag.knows_party:
                ag.knows_party = True
                ag.party_invited_by = "whisper"
                if self._day() <= PARTY_DAY and self._mod() < PARTY_END and ag.name != "Isabella Rodriguez":
                    ag.replan_pending = True
            if "sam" in low and "mayor" in low and not ag.knows_mayor:
                ag.knows_mayor = True
                ag.mayor_heard_from = "whisper"
            self._log_feed("whisper", f"Whispered to {ag.first_name}: {clean}", [ag.name])
            return {"ok": True, "agent": ag.name, "memory": clean}

    def interview(self, agent_name: str, question: str) -> Dict[str, Any]:
        with self._lock:
            ag = self.agents.get(agent_name)
            if not ag:
                return {"ok": False, "error": "agent not found"}
            mems = ag.memory.retrieve(question, self.sim_min, top_k=4)
            mem_txt = "; ".join(clip_words(m.description, 90) for m in mems)
            act = ag.current_activity
            sec = ag.current_sector
            role = ag.role
            intent = ag.intent if ag.intent_day == ag.plan_day else ""

        user = (
            f"You are {agent_name}, {role}. You are {act} at {sec}.\n"
            + (f"Your intention today: {intent}\n" if intent else "")
            + f"Memories: {mem_txt}\n"
            f"Question: {question.strip()[:200]}\n"
            f"Answer in character in 1-2 short sentences."
        )
        res = None
        if self.llm.enabled:
            # Player questions are top priority: synchronous, never queued behind sim jobs.
            retry = getattr(self.llm, "call_sync_with_retries", None)
            if callable(retry):
                res = retry("interview", user, INTERVIEW_SCHEMA, 90,
                            validator=lambda r: good_text(r.get("reply"), min_words=1))
            else:
                res = self.llm.call_sync("interview", SYSTEM_PREFIX, user, "interview", INTERVIEW_SCHEMA, max_tokens=90)
        with self._lock:
            self._note_role("interview", "attempted")
            if res and res.get("reply"):
                self._note_role("interview", "completed")
            else:
                self._note_role("interview", "fallbacks")
        if res and res.get("reply"):
            return {"ok": True, "agent": agent_name, "reply": str(res["reply"]).strip(), "source": "llm"}
        if self.llm.enabled:
            # Stanford agent_chat fail-safe.
            return {"ok": True, "agent": agent_name, "reply": "...", "source": "fail_safe"}
        fallback = f"I'm {act} at {sec}."
        if mems:
            fallback += " " + mems[0].description
        return {"ok": True, "agent": agent_name, "reply": fallback.strip(), "source": "template"}

    # ------------------------------------------------------------------ metrics / views
    def spread_metrics(self) -> List[Dict[str, Any]]:
        party = [n for n in self.agent_order if self.agents[n].knows_party]
        planned = [n for n in self.agent_order if self.agents[n].attending_party]
        declined = [n for n in self.agent_order if self.agents[n].knows_party and not self.agents[n].attending_party]
        mayor = [n for n in self.agent_order if self.agents[n].knows_mayor]
        total = len(self.agent_order)
        return [
            {
                "id": "valentines_party",
                "label": "Valentine's Day Party",
                "count": len(party),
                "attending": len(planned),
                "planned": len(planned),
                "planned_agents": planned,
                "declined": len(declined),
                "seen_at_party": len(self.party_seen),
                "seen_at_party_agents": [n for n in self.agent_order if n in self.party_seen],
                "total": total,
                "agents": party,
            },
            {"id": "mayoral_election", "label": "Sam's Mayoral Run", "count": len(mayor), "total": total, "agents": mayor},
        ]

    def role_metrics(self) -> Dict[str, Dict[str, Any]]:
        s = self.llm.stats()
        calls = s.get("calls_by_type", {})
        lats = s.get("avg_latency_by_type_s", {})
        out: Dict[str, Dict[str, Any]] = {}
        roles = list(self.role_stats)
        for role in roles:
            st = self.role_stats.get(role, {})
            c = int(calls.get(role, 0))
            fb = int(st.get("fallbacks", 0))
            completed = int(st.get("completed", 0))
            denom = completed + fb
            out[role] = {
                "calls": c,
                "avg_latency_s": lats.get(role, 0.0),
                "completed": completed,
                "fallbacks": fb,
                "fallback_rate": round(fb / denom, 3) if denom else 0.0,
            }
        return out

    def fallback_metrics(self) -> Dict[str, Any]:
        fb = sum(int(st.get("fallbacks", 0)) for r, st in self.role_stats.items() if r != "interview")
        done = sum(int(st.get("completed", 0)) for r, st in self.role_stats.items() if r != "interview")
        return {
            "fallback_rate": round(fb / (done + fb), 3) if done + fb else 0.0,
            "fail_safe_fallbacks": fb,
            "fallback_kind": "stanford_fail_safe_after_retries",
        }

    def plan_metrics(self) -> Dict[str, Any]:
        day_idx = self._day()
        n = max(1, len(self.agent_order))
        fresh = sum(1 for k in self.agent_order if self.agents[k].plan_day == day_idx and self.agents[k].daily_plan)
        intents = sum(1 for k in self.agent_order if self.agents[k].intent_day == day_idx)
        mism = 0
        for k in self.agent_order:
            ag = self.agents[k]
            if ag.chat_partner or ag.path or ag.block is None or self._agent_waiting(ag):
                continue
            if ag.current_sector and ag.current_sector != ag.block.sector:
                mism += 1
            elif ag.current_activity != ag.block.activity:
                mism += 1
        return {
            "fresh_plan_share": round(fresh / n, 3),
            "llm_intent_share": round(intents / n, 3),
            "activity_location_mismatches": mism,
        }

    def memory_metrics(self) -> Dict[str, Any]:
        nodes = sum(len(a.memory.nodes) for a in self.agents.values())
        return {
            "memory_nodes": nodes,
            "embed_cache": len(self.embedder._cache),
            "path_cache": self.maze._astar_cached.cache_info().currsize,
        }

    def perf_metrics(self) -> Dict[str, Any]:
        now_cpu = time.process_time()
        now_wall = time.monotonic()
        if now_wall - self._wall_prev >= 2.0:
            self._cpu_pct = 100.0 * (now_cpu - self._cpu_prev) / (now_wall - self._wall_prev)
            self._cpu_prev, self._wall_prev = now_cpu, now_wall
        avg_ms = 1000.0 * self._tick_time_s / self._tick_count if self._tick_count else 0.0
        return {
            "avg_tick_ms": round(avg_ms, 3),
            "max_tick_ms": round(1000.0 * self._tick_max_s, 2),
            "ticks": self._tick_count,
            "process_cpu_pct": round(self._cpu_pct, 1),
            "max_loop_ms": round(1000.0 * getattr(self, "_loop_max_s", 0.0), 2),
            "effective_speed": round(self.effective_speed(), 3),
        }

    def llm_metrics(self) -> Dict[str, Any]:
        s = self.llm.stats()
        sim_hours = max(1 / 60.0, self.sim_min / 60.0)
        s["calls_per_sim_hour"] = round(s["total_calls"] / sim_hours, 2)
        s["conversations"] = dict(self.conv_counts)
        s["roles"] = self.role_metrics()
        s["legacy_diffusion"] = self.legacy_diffusion
        s.update(self.llm_conversation_metrics())
        s.update(self.plan_metrics())
        s.update(self.fallback_metrics())
        return s

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            dt = self.current_datetime()
            agents_out = []
            for n in self.agent_order:
                ag = self.agents[n]
                conv = self.conversations.get(ag.active_conv_id) if ag.active_conv_id else None
                cur_turn = conv.current_turn(self.sim_min) if conv else None
                agents_out.append({
                    "name": ag.name,
                    "first_name": ag.first_name,
                    "sprite": ag.sprite,
                    "x": ag.tile[0],
                    "y": ag.tile[1],
                    "facing": ag.facing,
                    "sector": ag.current_sector,
                    "activity": ag.current_activity,
                    "emoji": ag.current_emoji,
                    "waiting_for_llm": self._agent_waiting(ag),
                    "chatting_with": ag.chat_partner,
                    "speech": cur_turn["text"] if (cur_turn and cur_turn.get("speaker") == ag.name) else "",
                    "attending_party": ag.knows_party,
                })
            return {
                "sim_min": self.sim_min,
                "day": self._day() + 1,
                "datetime": dt.strftime("%a, %b %d · %H:%M"),
                "hour": dt.hour + dt.minute / 60.0,
                "paused": self.paused,
                "speed": self.speed,
                "effective_speed": round(self.effective_speed(), 3),
                "agent_count": self.agent_count,
                "agents": agents_out,
                "conversations": [c.to_dict(self.sim_min) for c in self.conversations.values()],
                "spread": self.spread_metrics(),
                "feed": self.recent_feed[-14:][::-1],
                "llm": self.llm_metrics(),
                "embedder": {
                    "backend": self.embedder.backend,
                    "cache_hits": self.embedder.cache_hits,
                    "cache_misses": self.embedder.cache_misses,
                },
            }

    def compact_state(self) -> Dict[str, Any]:
        """Compact live payload: agents as arrays, short keys."""
        with self._lock:
            dt = self.current_datetime()
            rows = []
            for n in self.agent_order:
                ag = self.agents[n]
                speech = ""
                if ag.active_conv_id:
                    conv = self.conversations.get(ag.active_conv_id)
                    if conv:
                        t = conv.current_turn(self.sim_min)
                        if t and t.get("speaker") == ag.name:
                            speech = t["text"]
                rows.append([
                    ag.tile[0], ag.tile[1], ag.facing[0], ag.current_emoji, ag.current_activity,
                    speech, ag.current_sector, 1 if ag.knows_party else 0,
                    ag.chat_partner or "",
                ])
            llm = self.llm
            llm_lat = round(llm.total_latency_s / llm.total_calls, 2) if llm.total_calls else 0.0
            return {
                "m": self.sim_min,
                "d": self._day() + 1,
                "dt": dt.strftime("%a, %b %d · %H:%M"),
                "h": round(dt.hour + dt.minute / 60.0, 3),
                "p": 1 if self.paused else 0,
                "sp": self.speed,
                "n": self.agent_count,
                "names": self.agent_order,
                "a": rows,
                "spread": [[s["label"], s["count"], s["total"]] for s in self.spread_metrics()],
                "feed": [[f["kind"], f["time"], f["text"]] for f in self.recent_feed[-12:][::-1]],
                "llm": [1 if llm.healthy else 0, llm.model_name, llm.total_calls, round(llm.total_calls / max(1 / 60.0, self.sim_min / 60.0), 2), llm.queue_depth(), 1 if llm.enabled else 0, llm_lat],
            }

    def agent_detail(self, name: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            ag = self.agents.get(name)
            if not ag:
                return None
            conv = self.conversations.get(ag.active_conv_id) if ag.active_conv_id else None
            return {
                "name": ag.name,
                "first_name": ag.first_name,
                "age": ag.age,
                "innate": ag.innate,
                "learned": ag.learned,
                "currently": ag.currently,
                "lifestyle": ag.lifestyle,
                "sprite": ag.sprite,
                "home_sector": ag.home_sector,
                "sector": ag.current_sector,
                "activity": ag.current_activity,
                "emoji": ag.current_emoji,
                "intent": ag.intent if ag.intent_day == ag.plan_day else "",
                "knows_party": ag.knows_party,
                "attending_party": ag.attending_party,
                "party_rsvp": ag.party_rsvp,
                "party_invited_by": ag.party_invited_by,
                "knows_mayor": ag.knows_mayor,
                "relationships": self.relationships.top_for(ag.name),
                "plan": [b.to_dict() for b in ag.daily_plan],
                "memories": ag.memory.recent(14),
                "conversation": conv.to_dict(self.sim_min) if conv else None,
            }

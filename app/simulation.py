"""Tinyville Simulation Engine — Jetson-adapted port of Stanford Smallville.

Derived from Park et al. (2023) Generative Agents (Apache-2.0).

v0.2 LLM budget redesign ("what really needs the LLM"):
  * Daily plans: persona-seeded templates in code (0 LLM calls). The LLM writes at
    most one short daily "intent" line per agent, batched 5 agents per call, and the
    intent only colours the agent's flavour text; it never moves the agent, so the
    activity label and the location always come from the same schedule entry.
  * Encounters: greetings / small talk come from templates chosen by relationship
    and place. News (Valentine's party, Sam's mayoral run) spreads through code.
    Only news-bearing conversations may be escalated to the LLM for natural wording,
    within per-pair, per-agent and global budgets.
  * Reflections: code (salient-memory selection), at night, at most once per agent/day.
  * Player interviews: always LLM, synchronous, never queued behind other work.
"""
from __future__ import annotations

import json
import os
import queue
import random
import re
import threading
import time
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
    decide_to_talk_grammar,
    destination_batch_schema,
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

    @property
    def attending_party(self) -> bool:
        return self.party_rsvp == "attend"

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
        elif day_idx == PARTY_DAY and self.attending_party:
            blocks = self._insert_party(blocks)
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

    def apply_plan_override(self, hour: int, sector_name: str, activity: str, maze: Maze) -> None:
        if hour <= 0 or not sector_name or sector_name == "none":
            return
        start_m = max(6 * 60, min(21 * 60, hour * 60))
        end_m = min(22 * 60 + 30, start_m + 120)
        sector = self.home_sector if sector_name == HOME else maze.resolve_sector(sector_name)
        arena = self.home_arena if sector_name == HOME else None
        act = (activity or f"visiting {sector}").strip()[:70]
        kept = [b for b in self.daily_plan if not (start_m <= b.start_min < end_m and b.source != "invite")]
        before = [b for b in kept if b.start_min < start_m]
        resume = before[-1] if before else kept[0]
        kept.append(PlanBlock(start_m, sector, act, "✨", "llm_plan", arena))
        if not any(b.start_min == end_m for b in kept):
            kept.append(PlanBlock(end_m, resume.sector, resume.activity, resume.emoji, resume.source, resume.arena))
        kept.sort(key=lambda b: b.start_min)
        self.daily_plan = kept
        self.block_idx = -1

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

        # LLM budget knobs
        self.intent_batch = max(1, min(6, _env_int("LLM_INTENT_BATCH", 5)))
        self.llm_conv_enabled = os.environ.get("LLM_CONVERSATIONS", "1") == "1"
        # v0.3: daily caps are only a safety net; the adaptive budget is the real limit.
        self.llm_conv_per_agent_day = _env_int("LLM_CONV_PER_AGENT_DAY", 40)
        self.llm_conv_per_pair_day = _env_int("LLM_CONV_PER_PAIR_DAY", 6)
        # "auto" (default): nightly LLM reflections only while the GPU has headroom.
        # "1": always, "0": never.
        self.llm_reflections = os.environ.get("LLM_REFLECTIONS", "auto").strip().lower()
        self.llm_adaptive = os.environ.get("LLM_ADAPTIVE", "1") == "1"
        self.budget_fraction = min(0.9, max(0.05, _env_float("LLM_BUDGET_FRACTION", 0.80 if self.agent_count > 12 else 0.45)))
        self.latency_default_s = max(0.2, _env_float("LLM_LATENCY_DEFAULT_S", 2.5))
        self.llm_prefetch = os.environ.get("LLM_PREFETCH", "1") == "1"
        self.prefetch_ttl_s = max(5.0, _env_float("LLM_PREFETCH_TTL_S", 45.0))
        self.conv_timeout_s = max(1.0, _env_float("LLM_CONV_TIMEOUT_S", 15.0))
        self.conv_line_s = max(0.5, _env_float("LLM_CONV_LINE_S", 2.5))
        self.chat_cooldown = _env_int("CHAT_COOLDOWN_MIN", 50)
        if legacy_diffusion is not None:
            self.legacy_diffusion = bool(legacy_diffusion)
        else:
            self.legacy_diffusion = os.environ.get("LEGACY_DIFFUSION", "0") == "1"
        self.news_share_prob = _env_float("NEWS_SHARE_PROB", 0.06)
        self.mayor_share_prob = _env_float("MAYOR_SHARE_PROB", 0.02)
        self.llm_decide_to_talk = os.environ.get("LLM_DECIDE_TO_TALK", "1") == "1"
        self.llm_destinations = os.environ.get("LLM_DESTINATIONS", "1") == "1"
        self.llm_poignancy = os.environ.get("LLM_POIGNANCY", "auto").strip().lower()
        self.schedule_jitter_min = max(0, min(45, _env_int("SCHEDULE_JITTER_MIN", 15)))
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
        self.reset(self.agent_count)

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
        roles = ("conversation", "decide_to_talk", "destination", "daily_intent", "reflection", "poignancy", "interview")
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

    def budget_rates(self) -> Dict[str, float]:
        """Capacity and target in LLM calls per sim-hour, from live latency and sim speed."""
        lat = self._llm_latency()
        slots = self._llm_slots()
        speed = max(0.1, float(self.speed or 0.0))
        per_real_s = slots / lat
        real_s_per_sim_hour = 60.0 / speed
        cap = per_real_s * real_s_per_sim_hour
        return {
            "latency_s": lat,
            "slots": slots,
            "capacity_per_sim_hour": cap,
            "target_per_sim_hour": cap * self.budget_fraction,
            "target_per_real_s": per_real_s * self.budget_fraction,
        }

    def _refresh_budget(self) -> None:
        now = time.monotonic()
        dt = max(0.0, now - self._budget_t)
        self._budget_t = now
        rate = self.budget_rates()["target_per_real_s"]
        burst = 4.0
        self._budget_tokens = min(burst, self._budget_tokens + dt * rate)
        self._budget_target_integral += dt * rate

    def _take_budget(self, cost: float = 1.0) -> bool:
        if not self.llm_adaptive:
            return True
        self._refresh_budget()
        if self._budget_tokens >= cost:
            self._budget_tokens -= cost
            return True
        return False

    def _refund_budget(self, cost: float = 1.0) -> None:
        if self.llm_adaptive:
            self._budget_tokens = min(4.0, self._budget_tokens + cost)

    def _budget_available(self) -> bool:
        if not self.llm_adaptive:
            return True
        self._refresh_budget()
        return self._budget_tokens >= 1.0

    def _gpu_has_free_slot(self) -> bool:
        load, slots = self._llm_load()
        return load < slots

    def _gpu_idle(self) -> bool:
        load, _slots = self._llm_load()
        return load == 0

    def llm_conversation_metrics(self) -> Dict[str, Any]:
        with self._lock:
            m = self.llm_conv_stats
            avg = round(m["wait_s"] / m["wait_count"], 2) if m["wait_count"] else 0.0
            rates = self.budget_rates()
            sim_hours = max(1 / 60.0, self.sim_min / 60.0)
            try:
                total_calls = int(self.llm.stats().get("total_calls", 0) or 0)
            except Exception:
                total_calls = 0
            resolved = m["shown"] + m["discarded"]
            self._refresh_budget()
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
                "llm_budget": {
                    "adaptive": self.llm_adaptive,
                    "fraction": self.budget_fraction,
                    "latency_s": round(rates["latency_s"], 2),
                    "slots": rates["slots"],
                    "speed": self.speed,
                    "capacity_per_sim_hour": round(rates["capacity_per_sim_hour"], 2),
                    "target_per_sim_hour": round(rates["target_per_sim_hour"], 2),
                    "actual_calls_per_sim_hour": round(total_calls / sim_hours, 2),
                    "actual_llm_conversations_per_sim_hour": round(self.budget_stats["llm_conv_started"] / sim_hours, 2),
                    "target_conversations_so_far": round(self._budget_target_integral, 1),
                    "tokens": round(self._budget_tokens, 2),
                    "load": list(self._llm_load()),
                    **{k: v for k, v in self.budget_stats.items()},
                },
            }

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
                if conv.realtime:
                    # Real-time chats can end between ticks (or while paused).
                    # Apply the current schedule and resume the interrupted route now.
                    self._apply_block(ag, self._day(), self._mod())
                    if not ag.path and ag.target_tile and ag.tile != ag.target_tile:
                        ag.path = self.maze.find_path(ag.tile, ag.target_tile)
                        if ag.path and ag.path[0] == ag.tile:
                            ag.path.pop(0)
                        ag.arrived = not ag.path
                        ag.last_repath_min = self.sim_min
                self._refresh_label(ag)
        del self.conversations[conv.conv_id]

    def _fallback_conversation(self, conv: ActiveConversation, reason: str) -> None:
        if self.conversations.get(conv.conv_id) is not conv or conv.llm_state != "queued":
            return
        now = time.monotonic()
        if conv.prefetched:
            for key, pf in list(self.prefetches.items()):
                if pf.conv_id == conv.conv_id:
                    del self.prefetches[key]
        conv.llm_state = "dropped"
        conv.play_at = now
        m = self.llm_conv_stats
        m["discarded"] += 1
        m["wait_s"] += max(0.0, now - conv.requested_at)
        m["wait_count"] += 1
        m["timeouts" if reason == "timeout" else "failures"] += 1
        self.conv_counts["llm_dropped"] += 1
        self._note_role("conversation", "fallbacks")
        if not self.legacy_diffusion:
            a = self.agents.get(conv.participants[0])
            b = self.agents.get(conv.participants[1])
            if a and b:
                n_a = a.memory.add(conv.summary, kind="chat", sim_min=self.sim_min, partner=b.name)
                n_b = b.memory.add(conv.summary, kind="chat", sim_min=self.sim_min, partner=a.name)
                if self.llm.enabled and self.llm_poignancy != "0":
                    self._queue_poignancy(a.name, n_a.node_id, conv.summary)
                    self._queue_poignancy(b.name, n_b.node_id, conv.summary)
                self._log_feed("chat", conv.summary, [a.name, b.name])

    def _update_conversations(self) -> None:
        now = time.monotonic()
        for conv in list(self.conversations.values()):
            if not conv.realtime:
                if self.sim_min >= conv.end_min:
                    self._finish_conversation(conv)
                continue
            if conv.llm_state == "queued" and now - conv.requested_at >= self.conv_timeout_s:
                self._fallback_conversation(conv, "timeout")
            # Safety limit for very fast or manually stepped simulations.
            sim_limit = max(180.0, (self.conv_timeout_s + 4 * self.conv_line_s) * min(max(self.speed, 1.0), 5.0) * 1.5)
            if self.sim_min - conv.started_min >= sim_limit:
                if conv.llm_state == "queued":
                    self._fallback_conversation(conv, "timeout")
                self._finish_conversation(conv)
            elif conv.llm_state != "queued" and now - conv.play_at >= len(conv.turns) * conv.line_s:
                self._finish_conversation(conv)
        self._expire_prefetches(now)

    def _ticker_loop(self) -> None:
        last = time.monotonic()
        while not self._stop:
            time.sleep(0.25)
            now = time.monotonic()
            dt = min(1.0, now - last)
            last = now
            with self._lock:
                # Real-time deadlines apply whether the simulation is paused or running.
                if self.conversations or self.prefetches:
                    self._update_realtime_paused()
                if self.paused or self.speed <= 0 or self.__dict__.get("_waiting_for_model", False):
                    continue
                self._sim_accum += dt * self.speed
                steps = int(self._sim_accum)
                if steps > 0:
                    self._sim_accum -= steps
                    for _ in range(min(steps, 12)):
                        self.step_one_minute()

    def _update_realtime_paused(self) -> None:
        now = time.monotonic()
        for conv in list(self.conversations.values()):
            if not conv.realtime:
                continue
            if conv.llm_state == "queued" and now - conv.requested_at >= self.conv_timeout_s:
                self._fallback_conversation(conv, "timeout")
            if conv.llm_state != "queued" and now - conv.play_at >= len(conv.turns) * conv.line_s:
                self._finish_conversation(conv)
        self._expire_prefetches(now)

    def reset(self, agent_count: Optional[int] = None) -> None:
        with self._lock:
            if agent_count is not None:
                self.agent_count = max(1, min(len(self.all_specs), int(agent_count)))
                if "LLM_BUDGET_FRACTION" not in os.environ:
                    self.budget_fraction = 0.80 if self.agent_count > 12 else 0.45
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
            for n in self.agent_order:
                self._apply_block(self.agents[n], 0, self._mod(), force=True)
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
        if idx == ag.block_idx and not force and ag.block is ag.daily_plan[idx]:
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
        if blk is None:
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
                ag = self.agents[name]
                if ag.plan_day != day_idx:
                    ag.daily_plan = ag.build_schedule(day_idx, self.maze, self.rng, self.schedule_jitter_min)
                    ag.plan_day = day_idx
                    ag.block_idx = -1
                    ag.block = None

                if ag.chat_partner is not None:
                    continue

                self._apply_block(ag, day_idx, mod)

                # Resume walking if the route was interrupted (e.g. a chat stopped them mid-way)
                if (
                    not ag.path and ag.target_tile and ag.tile != ag.target_tile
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

            # 3. Daily LLM plans/intents, batched destination choice, and RSVP resolution
            if self.llm.enabled:
                self._maybe_request_intents(day_idx, mod)
                if self.llm_destinations and self.sim_min % 15 == 0:
                    self._maybe_request_destinations(day_idx, mod)
                if not self.legacy_diffusion and self.sim_min % 20 == 10:
                    self._maybe_resolve_rsvps(day_idx, mod)

            # 4. Nightly + poignancy-triggered reflection
            self._nightly_reflection_tick(day_idx, mod)
            if self.llm.enabled and self.sim_min % 20 == 5:
                self._maybe_midday_reflection(day_idx, mod)

            # 5. Encounters (with LLM replies pre-fetched for pairs about to meet)
            if self.sim_min % 3 == 0:
                if self.llm_prefetch and self.llm_conv_enabled and self.llm.enabled and self.legacy_diffusion:
                    self._maybe_prefetch(day_idx)
                self._check_encounters(mod, day_idx)

            if self.sim_min % 3 == 1:
                if self.__dict__.get("_pending_reflections"):
                    self._drain_reflections(day_idx)
                elif self.llm.enabled and self.llm_poignancy != "0":
                    self._maybe_request_poignancy()

            # 6. Drop stale LLM jobs
            if self.llm.enabled and self.sim_min % 2 == 0:
                self.llm.sweep_stale()

            dtick = time.perf_counter() - t0
            self._tick_time_s += dtick
            self._tick_count += 1
            if dtick > self._tick_max_s:
                self._tick_max_s = dtick

    # ------------------------------------------------------------------ encounters
    def _check_encounters(self, mod: int, day_idx: int) -> None:
        # Waiting or playing LLM conversations must not prevent other residents
        # from starting their own conversations.
        ordinary = sum(1 for c in self.conversations.values() if not c.realtime)
        if ordinary >= max(2, self.agent_count // 4):
            return
        cands = [
            self.agents[n] for n in self.agent_order
            if self.agents[n].chat_partner is None and not self.agents[n].asleep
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

                # v0.4 emergent mode: NO coin-flip news spreading in code.
                pair = self._pair_key(a, b)
                if pair in self._pending_decide_pairs:
                    continue
                has_potential_news = bool(self._news_between(a, b))
                first_meeting = b.name not in a.met
                if (a.path or b.path) and not has_potential_news and self.rng.random() > 0.35:
                    continue
                if (
                    self.llm_decide_to_talk
                    and self.llm_conv_enabled
                    and self.llm.enabled
                    and (has_potential_news or first_meeting)
                    and self._gpu_has_free_slot()
                    and self._budget_available()
                    and (self.agent_count <= 12 or not any(
                        c.realtime and c.llm_state == "queued" for c in self.conversations.values()
                    ))
                ):
                    if self._enqueue_decide_to_talk(a, b, day_idx):
                        break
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
        a_mem_s = " ".join(m.description[:90] for m in a_mems)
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
                if a.chat_partner is not None or b.chat_partner is not None or a.asleep or b.asleep:
                    return
                if not res or "talk" not in res:
                    self._note_role("decide_to_talk", "fallbacks")
                    self._start_conversation(a, b, day_idx, [])
                    return
                self._note_role("decide_to_talk", "completed")
                if not bool(res.get("talk")):
                    a.pair_last_chat[b.name] = self.sim_min - max(0, self.chat_cooldown - 15)
                    b.pair_last_chat[a.name] = self.sim_min - max(0, self.chat_cooldown - 15)
                    return
                topic = str(res.get("topic", "smalltalk")).strip().lower()
                hint_topics = []  # v0.4.1: never suggest a news topic
                self._start_conversation(a, b, day_idx, [], chosen_topic=topic, force_llm=True, hint_topics=hint_topics)

        def on_drop(_reason: str) -> None:
            with self._lock:
                self._pending_decide_pairs.discard(pair)
                self._note_role("decide_to_talk", "fallbacks")

        def is_stale() -> bool:
            return (
                self.agents.get(a.name) is not a
                or self.agents.get(b.name) is not b
                or a.chat_partner is not None
                or b.chat_partner is not None
                or self.sim_min - enqueued_min > 12
            )

        ok = self.llm.enqueue(
            priority=2,
            job_key=f"decide:{pair[0]}:{pair[1]}:{enqueued_min}",
            job_type="decide_to_talk",
            system_prompt=SYSTEM_PREFIX,
            user_prompt=user,
            schema_name="decide_to_talk",
            schema=DECIDE_TO_TALK_SCHEMA,
            max_tokens=20,
            callback=on_done,
            stale=is_stale,
            on_drop=on_drop,
            grammar=decide_to_talk_grammar(),
        )
        if not ok:
            self._pending_decide_pairs.discard(pair)
            self._note_role("decide_to_talk", "fallbacks")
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
        if effective_news:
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
            source="template",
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
                        x.party_rsvp = "attend"
                        x.ensure_party_in_plan(day_idx)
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
                elif self._want_llm_conversation(a, b, day_idx, bool(effective_news), first_meeting=(rel == "new")):
                    if effective_news:
                        self.escalation_stats["escalated"] += 1
                    self._enqueue_conversation(a, b, conv, day_idx)
            return

        queued = False
        if self.llm_conv_enabled and self.llm.enabled:
            potential_news = bool(self._news_between(a, b)) or bool(hint_topics)
            if potential_news:
                self.escalation_stats["considered"] += 1
            if force_llm:
                charged = True
                if self.agent_count > 12 and self.llm_adaptive:
                    # Decisions don't reserve conversation capacity. Charge the
                    # conversation itself and keep the same bounded waiting room.
                    load, slots = self._llm_load()
                    charged = load <= slots and self._take_budget()
                    if not charged:
                        key = "template_busy" if load > slots else "template_budget"
                        self.budget_stats[key] = self.budget_stats.get(key, 0) + 1
                if charged:
                    if potential_news:
                        self.escalation_stats["escalated"] += 1
                    queued = self._enqueue_conversation(a, b, conv, day_idx, chosen_topic=chosen_topic)
            elif self._want_llm_conversation(a, b, day_idx, potential_news, first_meeting=(rel == "new")):
                if potential_news:
                    self.escalation_stats["escalated"] += 1
                queued = self._enqueue_conversation(a, b, conv, day_idx, chosen_topic=chosen_topic)
        if not queued:
            self._note_role("conversation", "fallbacks")
            self.relationships.bump(a.name, b.name, 0.03)
            n_a = a.memory.add(summary, kind="chat", sim_min=self.sim_min, partner=b.name)
            n_b = b.memory.add(summary, kind="chat", sim_min=self.sim_min, partner=a.name)
            if self.llm.enabled and self.llm_poignancy != "0":
                self._queue_poignancy(a.name, n_a.node_id, summary)
                self._queue_poignancy(b.name, n_b.node_id, summary)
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

    def _has_spare_llm_budget(self) -> bool:
        """Spare budget: bucket nearly full, GPU has a free slot, and nothing is queued."""
        if not self.llm_adaptive:
            return False
        self._refresh_budget()
        if self._budget_tokens < 1.75:
            return False
        load, slots = self._llm_load()
        return load < slots and self.llm.queue_depth() == 0

    def _llm_conv_allowed(self, a: Agent, b: Agent, day_idx: int) -> bool:
        # Hold at most a couple of pairs for generated dialogue, leaving the
        # rest of the town free to walk and talk.
        active = sum(1 for c in self.conversations.values() if c.realtime and c.llm_state == "queued")
        if active >= (2 if self.agent_count <= 12 else 4):
            return False
        if a.llm_conv_days.get(day_idx, 0) >= self.llm_conv_per_agent_day:
            return False
        if b.llm_conv_days.get(day_idx, 0) >= self.llm_conv_per_agent_day:
            return False
        pair_count = a.llm_pair_days.get((b.name, day_idx), 0)
        if pair_count >= self.llm_conv_per_pair_day:
            # With spare budget, let a familiar pair have a few more LLM conversations.
            # An explicit cap of 0 still disables them.
            spare_cap = self.llm_conv_per_pair_day * 2
            return self.llm_conv_per_pair_day > 0 and pair_count < spare_cap and self._has_spare_llm_budget()
        return True

    def _has_nearby_priority(self, a: Agent, b: Agent, my_priority: int) -> bool:
        """True if another nearby pair that can chat now has a more important conversation."""
        if my_priority == 0:
            return False
        free = [self.agents[n] for n in self.agent_order
                if self.agents[n] is not a and self.agents[n] is not b
                and self.agents[n].chat_partner is None and not self.agents[n].asleep]
        for i in range(len(free)):
            x = free[i]
            for j in range(i + 1, len(free)):
                y = free[j]
                d = abs(x.tile[0] - y.tile[0]) + abs(x.tile[1] - y.tile[1])
                if d > 6:
                    continue
                last = x.pair_last_chat.get(y.name)
                if last is not None and self.sim_min - last < self.chat_cooldown:
                    continue
                pr = self._conv_priority(False, y.name not in x.met, self.relationships.get(x.name, y.name))
                if pr < my_priority:
                    return True
        return False

    def _want_llm_conversation(self, a: Agent, b: Agent, day_idx: int, news: bool, first_meeting: bool = False) -> bool:
        """Adaptive choice: use the LLM when it has a free slot and budget remains."""
        if not (self.llm_conv_enabled and self.llm.enabled and self.llm.check_health()):
            return False
        if not self.llm_adaptive and not news:
            return False
        if not self._llm_conv_allowed(a, b, day_idx):
            self.budget_stats["template_capped"] = self.budget_stats.get("template_capped", 0) + 1
            return False
        # Only start a live LLM conversation if the model can begin it promptly,
        # so the reply lands well inside the real-time timeout.
        load, slots = self._llm_load()
        interviewing = getattr(self.llm, "_interviews_active", 0) > 0
        # A larger town has more simultaneous encounters. Allow one conversation
        # to wait for the next free slot, provided there is still time to answer.
        limit = slots
        if self.agent_count > 12 and self.llm_adaptive:
            latency = self._llm_latency() or self.latency_default_s
            if latency * 2 < self.conv_timeout_s * 0.8:
                limit += 1
        if load >= limit or interviewing:
            self.budget_stats["template_busy"] += 1
            return False
        if self.llm_adaptive:
            pr = self._conv_priority(news, first_meeting, self.relationships.get(a.name, b.name))
            if news:
                # News may go slightly into debt, but not run away with the budget.
                self._refresh_budget()
                if self._budget_tokens >= 0.0:
                    self._budget_tokens -= 1.0
                    return True
                self.budget_stats["template_budget"] += 1
                return False
            # Keep the last bit of budget for a nearby pair with a more important chat.
            if self._budget_available() and self._budget_tokens < 1.75 and self._has_nearby_priority(a, b, pr):
                self.budget_stats["template_priority"] = self.budget_stats.get("template_priority", 0) + 1
                return False
        if not self._take_budget():
            self.budget_stats["template_budget"] += 1
            return False
        return True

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
        a_mem_txt = "; ".join(m.description[:90] for m in mems_a) or "nothing special"
        b_mem_txt = "; ".join(m.description[:90] for m in mems_b) or "nothing special"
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
            f"mentions_mayor (false unless turns mention mayor/election), "
            f"rsvp ('none' unless turns discuss attending Isabella's party; if invited, {second.first_name} weighs own schedule/lifestyle and may attend, decline, or maybe)."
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
                turns.append({"speaker": speaker.name, "text": line[:120]})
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
        summary = str(res.get("summary") or "").strip()[:140]
        if not summary:
            summary = f"{first.first_name} and {second.first_name} talked at {conv.sector}."
        conv.summary = summary
        raw_poig = res.get("poignancy")
        poig: Optional[int] = None
        if isinstance(raw_poig, (int, float)) and 1 <= int(raw_poig) <= 10:
            poig = int(raw_poig)

        mem_entry = (
            f"{summary} ({first.first_name}: \"{turns[0]['text']}\" / "
            f"{second.first_name}: \"{turns[1]['text']}\")"
        )[:260]
        if not self.legacy_diffusion:
            n_a = first.memory.add(mem_entry, kind="chat", sim_min=self.sim_min, importance=poig, partner=second.name)
            n_b = second.memory.add(mem_entry, kind="chat", sim_min=self.sim_min, importance=poig, partner=first.name)
            self._log_feed("chat", summary, [first.name, second.name])
            if poig is None and self.llm_poignancy != "0":
                self._queue_poignancy(first.name, n_a.node_id, mem_entry)
                self._queue_poignancy(second.name, n_b.node_id, mem_entry)
        else:
            first.memory.add(mem_entry, kind="chat", sim_min=self.sim_min, importance=poig, partner=second.name)
            second.memory.add(mem_entry, kind="chat", sim_min=self.sim_min, importance=poig, partner=first.name)

        rel_delta = str(res.get("rel_delta") or "neutral").strip().lower()
        rel_note = str(res.get("rel_note") or "").strip()[:90]
        self.relationships.update_from_llm(first.name, second.name, rel_delta=rel_delta, note=rel_note)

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
            if listener.name != "Isabella Rodriguez":
                if rsvp == "attend":
                    listener.party_rsvp = "attend"
                    listener.ensure_party_in_plan(day_idx)
                elif rsvp == "decline":
                    listener.party_rsvp = "decline"
                    listener.remove_party_from_plan()
                elif listener.party_rsvp == "none":
                    # Undecided after hearing about the party; resolves via _maybe_resolve_rsvps.
                    listener.party_rsvp = "maybe"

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

    def _enqueue_conversation(
        self,
        a: Agent,
        b: Agent,
        conv: ActiveConversation,
        day_idx: int,
        count: bool = True,
        chosen_topic: str = "",
    ) -> bool:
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
        conv.llm_kind = conv.kind
        self._note_role("conversation", "attempted")
        user = self._conversation_prompt(first, second, conv.kind, conv.topics, day_idx, conv.sector, chosen_topic=chosen_topic)
        schema = conversation_schema(self._valid_replan_sectors())

        def on_done(res: Optional[Dict[str, Any]]) -> None:
            with self._lock:
                live = self.conversations.get(conv.conv_id)
                if live is not conv or conv.llm_state != "queued":
                    return
                now = time.monotonic()
                if now - conv.requested_at >= self.conv_timeout_s:
                    self._fallback_conversation(conv, "timeout")
                    return
                turns = self._parse_turns(res, first, second)
                if len(turns) >= 2 and isinstance(res, dict):
                    self._apply_llm_conversation_effects(conv, first, second, turns, res, day_idx)
                    self._show_llm_turns(conv, turns, now, now - conv.requested_at)
                else:
                    self._fallback_conversation(conv, "failure")

        def on_drop(reason: str) -> None:
            with self._lock:
                self._fallback_conversation(conv, "timeout" if reason == "stale" else "failure")

        def is_stale() -> bool:
            return (
                self.conversations.get(conv.conv_id) is not conv
                or conv.llm_state != "queued"
                or time.monotonic() - conv.requested_at >= self.conv_timeout_s
            )

        conv.realtime = True
        conv.requested_at = time.monotonic()
        conv.line_s = self.conv_line_s
        conv.llm_state = "queued"

        ok = self.llm.enqueue(
            priority=1,
            job_key=f"conv:{conv.conv_id}",
            job_type="conversation",
            system_prompt=SYSTEM_PREFIX,
            user_prompt=user,
            schema_name="conversation",
            schema=schema,
            max_tokens=240,
            callback=on_done,
            stale=is_stale,
            on_drop=on_drop,
        )
        if not ok:
            conv.realtime = False
            conv.llm_state = "none"
            if self.llm_adaptive:
                self._refund_budget(1.0)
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
                if not self._llm_conv_allowed(a, b, day_idx):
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
                        if pf.state == "ready" and now - conv.requested_at < self.conv_timeout_s:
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
                return conv is None or conv.llm_state != "queued" or time.monotonic() - conv.requested_at >= self.conv_timeout_s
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
            self._refund_budget(1.0)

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
        for key, pf in list(self.prefetches.items()):
            if pf.conv_id is not None:
                continue
            age = now - pf.requested_at
            if pf.state == "failed" or age > self.prefetch_ttl_s or (
                pf.state == "ready" and now - pf.ready_at > self.prefetch_ttl_s
            ):
                self.prefetches.pop(key, None)
                self.budget_stats["prefetch_wasted"] += 1

    # ------------------------------------------------------------------ daily intents (batched LLM)
    def _maybe_request_intents(self, day_idx: int, mod: int) -> None:
        pending = [
            self.agents[n] for n in self.agent_order
            if self.agents[n].intent_requested_day != day_idx
        ]
        if not pending or not self.llm.check_health():
            return
        if self.agent_count > 12 and self._ticker_thread is not None and day_idx > 0:
            # Spread midnight planning so it doesn't fill the queue at once.
            load, slots = self._llm_load()
            if load >= slots:
                return
        # v0.4.1: enqueue at most one batch per tick so 25-agent mornings don't run
        # 25 uncached ONNX embeddings on a single tick.
        self._enqueue_intent_batch(pending[: self.intent_batch], day_idx)

    def _enqueue_intent_batch(self, batch: List[Agent], day_idx: int) -> None:
        dt = self.current_datetime()
        lines = []
        for k, ag in enumerate(batch, 1):
            focus = ag.currently.replace(ag.name, "").strip()[:75]
            mems = ag.memory.retrieve(f"{ag.name} plans for today", self.sim_min, top_k=2)
            mem_s = "; ".join(m.description[:65] for m in mems)
            extra = f" | mem: {mem_s}" if mem_s else ""
            rsvp_txt = ""
            if ag.knows_party and ag.name != "Isabella Rodriguez":
                rsvp_txt = f" | knows about Isabella's Valentine's party, current answer: {ag.party_rsvp}"
            lines.append(f"{k}. {ag.name} ({ag.role}; {ag.lifestyle[:60]}): {focus}{extra}{rsvp_txt}")
        valid_sectors = [HOME] + list(PUBLIC_HUBS)
        user = (
            f"Today is {dt.strftime('%A %b %d')}. For each resident in order, choose wake_hour (6-9), "
            f"a short personal intent (<12 words), optional schedule override (override_hour 0 for none, or 9/11/13/15/17/19, "
            f"override_sector from {valid_sectors} or 'none', short override_activity), and party_rsvp. "
            f"party_rsvp: only for a resident listed as knowing about the party, weighing their own plans, commitments, "
            f"lifestyle and how they know Isabella; attend, decline, or none if still undecided. Otherwise none. "
            f"The intent must be a short phrase, never a field name.\n"
            + "\n".join(lines)
        )
        names = [ag.name for ag in batch]
        schema = daily_plan_batch_schema(len(batch), valid_sectors)
        self._note_role("daily_intent", "attempted")

        def on_done(res: Optional[Dict[str, Any]]) -> None:
            if not isinstance(res, dict):
                with self._lock:
                    self._note_role("daily_intent", "fallbacks")
                return
            with self._lock:
                plans = res.get("plans")
                legacy_intents = res.get("intents")
                if isinstance(plans, list):
                    self._note_role("daily_intent", "completed")
                    for ag_name, item in zip(names, plans):
                        ag = self.agents.get(ag_name)
                        if ag is None or ag.plan_day != day_idx or not isinstance(item, dict):
                            continue
                        txt = str(item.get("intent") or "").strip()
                        txt = re.sub(r"^\d+[.)]\s*", "", txt).replace(ag.name + ":", "").strip()[:120]
                        if txt:
                            ag.intent = txt
                            ag.intent_day = day_idx
                            ag.memory.add(f"{ag.name}'s intention for today: {txt}", "thought", self.sim_min, importance=5)
                        wh = item.get("wake_hour")
                        if isinstance(wh, int):
                            ag.apply_wake_hour(wh)
                        oh = item.get("override_hour")
                        os_sec = str(item.get("override_sector") or "none").strip()
                        os_act = str(item.get("override_activity") or "").strip()
                        if isinstance(oh, int) and oh > 0 and os_sec != "none":
                            ag.apply_plan_override(oh, os_sec, os_act, self.maze)
                        pr = str(item.get("party_rsvp") or "none").strip().lower()
                        if ag.knows_party and ag.name != "Isabella Rodriguez":
                            if pr == "attend" and (day_idx == PARTY_DAY or ag.party_rsvp == "attend"):
                                ag.party_rsvp = "attend"
                                ag.ensure_party_in_plan(day_idx)
                            elif pr == "decline":
                                ag.party_rsvp = "decline"
                                ag.remove_party_from_plan()
                elif isinstance(legacy_intents, list):
                    self._note_role("daily_intent", "completed")
                    for ag_name, intent in zip(names, legacy_intents):
                        ag = self.agents.get(ag_name)
                        if ag is None or ag.plan_day != day_idx:
                            continue
                        txt = str(intent).strip()
                        txt = re.sub(r"^\d+[.)]\s*", "", txt).replace(ag.name + ":", "").strip()[:120]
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

        ok = self.llm.enqueue(
            priority=3,
            job_key=f"intent:{day_idx}:{names[0]}",
            job_type="daily_intent",
            system_prompt=SYSTEM_PREFIX,
            user_prompt=user,
            schema_name="daily_plans",
            schema=schema,
            max_tokens=40 + 72 * len(batch),
            callback=on_done,
            stale=lambda: self._day() != day_idx,
            on_drop=on_drop,
        )
        if ok:
            self.intent_batches += 1
            if self.llm_adaptive:
                self._refresh_budget()
                self._budget_tokens = max(0.0, self._budget_tokens - 0.5)
            for ag in batch:
                ag.intent_requested_day = day_idx

    def _maybe_request_destinations(self, day_idx: int, mod: int) -> None:
        if mod < 8 * 60 + 30 or mod > 20 * 60 + 30:
            return
        slot = day_idx * 24 + mod // 60  # v0.4.1: one batched destination choice per sim-hour
        if slot == self._dest_last_slot:
            return
        if not self._gpu_has_free_slot() or not self._budget_available():
            return
        if not self.llm.check_health():
            return
        cands: List[Tuple[Agent, int]] = []
        for name in self.agent_order:
            ag = self.agents[name]
            if ag.asleep or ag.chat_partner is not None:
                continue
            nxt_idx = -1
            for i, b in enumerate(ag.daily_plan):
                if b.start_min > mod and b.activity != "sleeping" and b.source not in ("invite", "llm_dest", "llm_plan"):
                    nxt_idx = i
                    break
            if nxt_idx >= 0 and (day_idx, nxt_idx) not in ag.dest_routed_blocks:
                cands.append((ag, nxt_idx))
        if not cands:
            return
        self._dest_last_slot = slot
        batch = cands[: self.intent_batch]
        self._enqueue_destination_batch(batch, day_idx, slot)

    def _enqueue_destination_batch(self, batch: List[Tuple[Agent, int]], day_idx: int, slot: int) -> None:
        valid_sectors = [HOME] + list(PUBLIC_HUBS)
        valid_arenas = ["any", "cafe", "common room", "park", "library", "bar", "store", "home"]
        ag_names = [ag.name for ag, _ in batch]
        lines = []
        for k, (ag, bidx) in enumerate(batch, 1):
            blk = ag.daily_plan[bidx]
            mems = ag.memory.retrieve(f"{ag.name} {ag.intent} plans", self.sim_min, top_k=2)
            mem_s = "; ".join(m.description[:60] for m in mems)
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

        def on_done(res: Optional[Dict[str, Any]]) -> None:
            with self._lock:
                if not res or not isinstance(res.get("choices"), list):
                    self._note_role("destination", "fallbacks")
                    return
                self._note_role("destination", "completed")
                for ch in res["choices"]:
                    if not isinstance(ch, dict):
                        continue
                    aname = str(ch.get("agent") or "")
                    ag = self.agents.get(aname)
                    bidx = idx_map.get(aname)
                    if ag is None or bidx is None or ag.plan_day != day_idx or bidx >= len(ag.daily_plan):
                        continue
                    blk = ag.daily_plan[bidx]
                    if blk.source == "invite":
                        continue
                    sec_raw = str(ch.get("sector") or "").strip()
                    if not sec_raw:
                        continue
                    sec = ag.home_sector if sec_raw == HOME else self.maze.resolve_sector(sec_raw)
                    arn_raw = str(ch.get("arena") or "any").strip()
                    arn = ag.home_arena if sec_raw == HOME else (None if arn_raw == "any" else arn_raw)
                    act = str(ch.get("activity") or blk.activity).strip()[:70]
                    blk.sector = sec
                    blk.arena = arn
                    blk.activity = act or blk.activity
                    blk.source = "llm_dest"
                    ag.dest_routed_blocks.add((day_idx, bidx))

        def on_drop(_reason: str) -> None:
            with self._lock:
                self._note_role("destination", "fallbacks")

        ok = self.llm.enqueue(
            priority=3,
            job_key=f"dest:{day_idx}:{slot}:{ag_names[0]}",
            job_type="destination",
            system_prompt=SYSTEM_PREFIX,
            user_prompt=user,
            schema_name="destinations",
            schema=schema,
            max_tokens=30 + 45 * len(batch),
            callback=on_done,
            stale=lambda: self._day() != day_idx,
            on_drop=on_drop,
        )
        if ok:
            if self.llm_adaptive:
                self._take_budget()
        else:
            self._note_role("destination", "fallbacks")

    def _queue_poignancy(self, agent_name: str, node_id: int, text: str) -> None:
        if len(self._poignancy_buffer) < 24:
            self._poignancy_buffer.append((agent_name, node_id, text[:110]))

    def _maybe_request_poignancy(self) -> None:
        if len(self._poignancy_buffer) < 5:
            return
        # v0.4.1: background priority already yields to conversations; requiring a fully
        # idle GPU starved this role. Run when a slot is free and spare budget remains.
        if self.llm_poignancy == "auto" and not (self._gpu_has_free_slot() and self._budget_available()):
            return
        size = 6
        if self.agent_count > 12 and self.llm_poignancy == "auto" and self.llm_adaptive:
            size = 12
            buffered = len(self._poignancy_buffer)
            # Collect larger batches, and prefer idle periods unless the buffer fills.
            if buffered < 12 and 8 * 60 <= self._mod() < 21 * 60:
                return
            if not self._gpu_idle() and buffered < 18:
                return
        if not self.llm.check_health():
            return
        batch = self._poignancy_buffer[:size]
        del self._poignancy_buffer[:size]
        ids = [nid for _, nid, _ in batch]
        lines = [f"{nid}: {txt}" for _, nid, txt in batch]
        user = (
            "On the scale of 1 to 10, where 1 is purely mundane (e.g., routine morning greetings) and 10 is "
            "extremely poignant (e.g., a conversation about breaking up, a fight), rate the likely poignancy of "
            "each memory for the resident who has it. Return JSON scores with each id.\n" + "\n".join(lines)
        )
        schema = poignancy_batch_schema(ids)
        self._note_role("poignancy", "attempted")

        def on_done(res: Optional[Dict[str, Any]]) -> None:
            with self._lock:
                if not res or not isinstance(res.get("scores"), list):
                    self._note_role("poignancy", "fallbacks")
                    return
                self._note_role("poignancy", "completed")
                by_id = {nid: aname for aname, nid, _ in batch}
                for item in res["scores"]:
                    if not isinstance(item, dict):
                        continue
                    nid = item.get("id")
                    sc = item.get("score")
                    aname = by_id.get(nid)
                    if aname and isinstance(sc, int):
                        ag = self.agents.get(aname)
                        if ag:
                            ag.memory.update_importance(nid, sc)

        def on_drop(_reason: str) -> None:
            with self._lock:
                self._note_role("poignancy", "fallbacks")

        ok = self.llm.enqueue(
            priority=4,
            job_key=f"poig:{ids[0]}:{ids[-1]}",
            job_type="poignancy",
            system_prompt=SYSTEM_PREFIX,
            user_prompt=user,
            schema_name="poignancy",
            schema=schema,
            max_tokens=20 + 20 * len(batch),
            callback=on_done,
            on_drop=on_drop,
        )
        if ok:
            if self.llm_adaptive:
                self._take_budget(0.5)
        else:
            self._note_role("poignancy", "fallbacks")

    def _maybe_resolve_rsvps(self, day_idx: int, mod: int) -> None:
        """Batch undecided ('maybe') party RSVPs into one neutral LLM decision.

        Residents weigh their 5pm schedule, commitments, lifestyle, and relationship
        with Isabella. On Day 1 they may remain 'maybe'; on Day 2 before the party
        (by 16:30) they resolve to 'attend' or 'decline'.
        """
        if day_idx > PARTY_DAY or (day_idx == PARTY_DAY and mod >= PARTY_START - 20):
            return
        if mod < 9 * 60 or mod > 21 * 60:
            return
        final_check = day_idx == PARTY_DAY and mod >= 15 * 60
        if not (self.llm.check_health() and (
            (self._gpu_has_free_slot() and self._budget_available())
            or (final_check and self.llm.queue_depth() < 2)
        )):
            return
        allow_maybe = day_idx < PARTY_DAY or mod < 12 * 60
        phase = 0 if allow_maybe else 1
        cands = [
            self.agents[n] for n in self.agent_order
            if self.agents[n].knows_party
            and self.agents[n].name != "Isabella Rodriguez"
            and self.agents[n].party_rsvp == "maybe"
            and self.agents[n].rsvp_requested_day < day_idx * 2 + phase
        ]
        if not cands:
            return
        batch = cands[: self.intent_batch]
        names = [ag.name for ag in batch]
        rows = []
        for ag in batch:
            plan5 = "free"
            for b in ag.daily_plan:
                if b.start_min <= PARTY_START:
                    plan5 = f"{b.activity} at {b.sector}"
            rel = self.relationships.get(ag.name, "Isabella Rodriguez")
            rel_s = (
                "close friend" if rel >= 0.4
                else ("friendly acquaintance" if rel >= 0.15 else ("uneasy" if rel < 0 else "acquaintance"))
            )
            rows.append(
                f"- {ag.name} ({ag.innate}): {ag.role}. {ag.lifestyle} "
                f"At 5pm: {plan5}. Knows Isabella: {rel_s}. Focus: {ag.currently[:95]}"
            )
        opts = "attend, decline, or maybe" if allow_maybe else "attend or decline"
        user = (
            "Isabella Rodriguez is hosting a Valentine's Day party at Hobbs Cafe on Tuesday Feb 14 from 5pm to 7pm.\n"
            f"For each resident below, decide whether they will {opts}, weighing their 5pm schedule, commitments, "
            "personality, lifestyle, and how well they know Isabella.\n"
            + "\n".join(rows)
        )
        schema = rsvp_batch_schema(names, allow_maybe=allow_maybe)
        self._note_role("rsvp", "attempted")

        def on_done(res: Optional[Dict[str, Any]]) -> None:
            with self._lock:
                if not res or not isinstance(res.get("decisions"), list):
                    self._note_role("rsvp", "fallbacks")
                    retry_pending()
                    return
                self._note_role("rsvp", "completed")
                for item in res["decisions"]:
                    if not isinstance(item, dict):
                        continue
                    aname = str(item.get("agent") or "")
                    ans = str(item.get("rsvp") or "").strip().lower()
                    reason = str(item.get("reason") or "").strip()[:80]
                    ag = self.agents.get(aname)
                    if ag is None or not ag.knows_party or ag.name == "Isabella Rodriguez":
                        continue
                    if ans == "attend":
                        ag.party_rsvp = "attend"
                        ag.ensure_party_in_plan(day_idx)
                        ag.memory.add(
                            f"{ag.name} decided to attend Isabella's Valentine's Day party ({reason or 'free at 5pm'}).",
                            kind="thought", sim_min=self.sim_min, importance=6,
                        )
                    elif ans == "decline":
                        ag.party_rsvp = "decline"
                        ag.remove_party_from_plan()
                        ag.memory.add(
                            f"{ag.name} decided to decline Isabella's Valentine's Day party ({reason or 'other plans'}).",
                            kind="thought", sim_min=self.sim_min, importance=5,
                        )

        def retry_pending() -> None:
            for n in names:
                ag = self.agents.get(n)
                if ag is not None and ag.party_rsvp == "maybe" and (not allow_maybe or day_idx == PARTY_DAY):
                    # Late failures retry in the final afternoon window.
                    if final_check or not allow_maybe:
                        ag.rsvp_requested_day = day_idx * 2 + phase - 1

        def on_drop(_reason: str) -> None:
            with self._lock:
                self._note_role("rsvp", "fallbacks")
                retry_pending()

        previous = {ag.name: ag.rsvp_requested_day for ag in batch}
        for ag in batch:
            ag.rsvp_requested_day = day_idx * 2 + phase
        ok = self.llm.enqueue(
            priority=1 if final_check else 3,
            job_key=f"rsvp:{day_idx}:{phase}:{names[0]}",
            job_type="rsvp",
            system_prompt=SYSTEM_PREFIX,
            user_prompt=user,
            schema_name="rsvp",
            schema=schema,
            max_tokens=40 + 36 * len(batch),
            callback=on_done,
            stale=lambda: self._day() > PARTY_DAY,
            on_drop=on_drop,
        )
        if ok:
            if self.llm_adaptive:
                self._take_budget(0.5)
        else:
            for ag in batch:
                ag.rsvp_requested_day = previous[ag.name]
            self._note_role("rsvp", "fallbacks")

    def _maybe_midday_reflection(self, day_idx: int, mod: int) -> None:
        if mod < 11 * 60 or mod >= 21 * 60 or self.llm_reflections in ("0", "off", "false", "no"):
            return
        if not (self._gpu_idle() and self._budget_available()):
            return
        for name in self.agent_order:
            ag = self.agents[name]
            if ag.midday_reflected_day == day_idx:
                continue
            if ag.memory.should_reflect(150):
                ag.midday_reflected_day = day_idx
                ag.memory.reset_importance_accumulator()
                snap = self._reflection_snapshot(ag, day_idx)
                if snap is not None:
                    if self._ticker_thread is not None and not self._stop:
                        # Embedding-heavy keyword extraction must not run on the tick
                        # (it caused ~140 ms ticks on the Jetson).
                        self.__dict__.setdefault("_midday_reflection_jobs", []).append((ag, day_idx))
                    else:
                        self._apply_reflection(ag, day_idx, self._compute_reflection(snap))
                break

    # ------------------------------------------------------------------ reflection (code)
    def _drain_reflections(self, day_idx: int) -> None:
        pending = self.__dict__.setdefault("_pending_reflections", [])
        if not pending:
            return
        pending[:] = [p for p in pending if p[1] == day_idx and self.agents.get(p[0].name) is p[0]]
        if not pending or not self.llm.enabled:
            return
        if not self._gpu_idle() or not self._budget_available():
            return
        if any(c.realtime and c.llm_state == "queued" for c in self.conversations.values()):
            return
        if not self.llm.check_health():
            return
        ag, day, bits = pending[0]
        if self._enqueue_reflection(ag, day, bits):
            pending.pop(0)
            self._take_budget(0.5)
            self.budget_stats["reflect_llm"] += 1

    def _reflection_snapshot(self, ag: Agent, day_idx: int) -> Optional[Dict[str, Any]]:
        today = [n for n in ag.memory.nodes if n.created_min > self.sim_min - 16 * 60 and n.kind != "thought"]
        if len(today) < 2:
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

    def _nightly_reflection_tick(self, day_idx: int, mod: int) -> None:
        state = self.__dict__.get("_reflection_work")
        evening = mod >= 21 * 60 + 30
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
            if result is not None and self.agents.get(ag.name) is ag:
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
        insight = result["insight"]
        bits = result["bits"]
        ag.memory.add(insight, "thought", self.sim_min, importance=6)
        ag.memory.reset_importance_accumulator()
        self._log_feed("thought", f"{ag.first_name} reflected on the day.", [ag.name])
        if self.llm_reflections in ("0", "off", "false", "no") or not self.llm.enabled:
            return
        if self.llm_reflections == "auto":
            # Only spend GPU time on nightly reflections while it is otherwise idle and
            # the adaptive budget has room; conversations keep priority.
            if self.llm_adaptive:
                pending = self.__dict__.setdefault("_pending_reflections", [])
                if len(pending) < len(self.agent_order):
                    pending.append((ag, day_idx, bits))
                self._drain_reflections(self._day())
            return
        if self.llm.check_health():
            if self._enqueue_reflection(ag, day_idx, bits):
                self.budget_stats["reflect_llm"] += 1

    def _enqueue_reflection(self, ag: Agent, day_idx: int, bits: List[str]) -> None:
        user = (
            f"{ag.name} ({ag.role}) reflects on the day. Key moments: {'; '.join(b[:90] for b in bits)}.\n"
            f"Write one short first-person insight under 20 words."
        )

        self._note_role("reflection", "attempted")

        def on_done(res: Optional[Dict[str, Any]]) -> None:
            if res and res.get("insight"):
                insight = str(res["insight"]).strip()[:180]
                self.embedder.embed(insight.strip())
                with self._lock:
                    self._note_role("reflection", "completed")
                    if self.agents.get(ag.name) is ag:
                        ag.memory.add(insight, "thought", self.sim_min, importance=7)
            else:
                with self._lock:
                    self._note_role("reflection", "fallbacks")

        return bool(self.llm.enqueue(
            priority=4,
            job_key=f"reflect:{ag.name}:{day_idx}",
            job_type="reflection",
            system_prompt=SYSTEM_PREFIX,
            user_prompt=user,
            schema_name="reflection",
            schema=REFLECTION_SCHEMA,
            max_tokens=60,
            callback=on_done,
            stale=lambda: self._day() != day_idx or self.agents.get(ag.name) is not ag,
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
                if "skip" not in low and "decline" not in low and "not go" not in low:
                    ag.party_rsvp = "attend"
                    ag.ensure_party_in_plan(self._day())
                else:
                    ag.party_rsvp = "decline"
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
            mem_txt = "; ".join(m.description[:90] for m in mems)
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
            res = self.llm.call_sync("interview", SYSTEM_PREFIX, user, "interview", INTERVIEW_SCHEMA, max_tokens=90)
        with self._lock:
            self._note_role("interview", "attempted")
            if res and res.get("reply"):
                self._note_role("interview", "completed")
            else:
                self._note_role("interview", "fallbacks")
        if res and res.get("reply"):
            return {"ok": True, "agent": agent_name, "reply": str(res["reply"]).strip(), "source": "llm"}
        fallback = f"I'm {act} at {sec}."
        if mems:
            fallback += " " + mems[0].description
        return {"ok": True, "agent": agent_name, "reply": fallback.strip(), "source": "template"}

    # ------------------------------------------------------------------ metrics / views
    def spread_metrics(self) -> List[Dict[str, Any]]:
        party = [n for n in self.agent_order if self.agents[n].knows_party]
        attending = [n for n in self.agent_order if self.agents[n].attending_party]
        declined = [n for n in self.agent_order if self.agents[n].party_rsvp == "decline"]
        mayor = [n for n in self.agent_order if self.agents[n].knows_mayor]
        total = len(self.agent_order)
        return [
            {
                "id": "valentines_party",
                "label": "Valentine's Day Party",
                "count": len(party),
                "attending": len(attending),
                "declined": len(declined),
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
        for role, st in self.role_stats.items():
            c = int(calls.get(role, 0))
            fb = int(st.get("fallbacks", 0))
            denom = c + fb
            out[role] = {
                "calls": c,
                "avg_latency_s": lats.get(role, 0.0),
                "fallbacks": fb,
                "fallback_rate": round(fb / denom, 3) if denom else 0.0,
            }
        return out

    def plan_metrics(self) -> Dict[str, Any]:
        day_idx = self._day()
        n = max(1, len(self.agent_order))
        fresh = sum(1 for k in self.agent_order if self.agents[k].plan_day == day_idx and self.agents[k].daily_plan)
        intents = sum(1 for k in self.agent_order if self.agents[k].intent_day == day_idx)
        mism = 0
        for k in self.agent_order:
            ag = self.agents[k]
            if ag.chat_partner or ag.path or ag.block is None:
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
                "llm": [1 if llm.healthy else 0, llm.model_name, llm.total_calls, round(llm.total_calls / max(1 / 60.0, self.sim_min / 60.0), 2), llm.queue_depth(), 1 if llm.enabled else 0],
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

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
    INTENT_SCHEMA,
    INTERVIEW_SCHEMA,
    REFLECTION_SCHEMA,
    SYSTEM_PREFIX,
    LocalLLMClient,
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

    def current_turn(self, sim_min: int) -> Optional[Dict[str, str]]:
        if not self.turns:
            return None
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
        }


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

        self.asleep: bool = False

    @property
    def attending_party(self) -> bool:
        return self.knows_party

    def build_schedule(self, day_idx: int, maze: Maze) -> List[PlanBlock]:
        rows = SCHEDULES.get(self.name, DEFAULT_SCHEDULE)
        blocks: List[PlanBlock] = []
        for t, sec, act, emo in rows:
            sector = self.home_sector if sec == HOME else maze.resolve_sector(sec)
            arena = self.home_arena if sec == HOME else None
            blocks.append(PlanBlock(_hm(t), sector, act, emo, "template", arena))
        # Isabella hosts the party on Tuesday evening
        if day_idx == PARTY_DAY and self.name == "Isabella Rodriguez":
            blocks = [b for b in blocks if not (PARTY_START <= b.start_min < PARTY_END)]
            blocks.append(PlanBlock(PARTY_START, "Hobbs Cafe", "hosting the Valentine's Day party!", "🎉", "invite"))
            blocks.append(PlanBlock(PARTY_END, "Hobbs Cafe", "tidying up after the party", "☕"))
        elif day_idx == PARTY_DAY and self.knows_party:
            blocks = self._insert_party(blocks)
        blocks.sort(key=lambda b: b.start_min)
        return blocks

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
        default_n = int(os.environ.get("DEFAULT_AGENTS", "12"))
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
        self.llm_conv_per_agent_day = _env_int("LLM_CONV_PER_AGENT_DAY", 2)
        self.llm_conv_per_pair_day = _env_int("LLM_CONV_PER_PAIR_DAY", 1)
        self.llm_reflections = os.environ.get("LLM_REFLECTIONS", "0") == "1"
        self.chat_cooldown = _env_int("CHAT_COOLDOWN_MIN", 50)
        self.news_share_prob = _env_float("NEWS_SHARE_PROB", 0.06)
        self.mayor_share_prob = _env_float("MAYOR_SHARE_PROB", 0.02)

        self.agents: Dict[str, Agent] = {}
        self.agent_order: List[str] = []
        self.sim_min: int = 0
        self.speed: float = float(os.environ.get("DEFAULT_SPEED", "2"))
        self.paused: bool = False
        self._sim_accum: float = 0.0

        self.conversations: Dict[int, ActiveConversation] = {}
        self.recent_feed: List[Dict[str, Any]] = []
        self._next_conv_id = 1
        self.conv_counts = {"template_smalltalk": 0, "template_news": 0, "llm_news": 0, "llm_dropped": 0}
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
        self.llm.stop()

    def _ticker_loop(self) -> None:
        last = time.monotonic()
        while not self._stop:
            time.sleep(0.25)
            now = time.monotonic()
            dt = min(1.0, now - last)
            last = now
            with self._lock:
                if self.paused or self.speed <= 0:
                    continue
                self._sim_accum += dt * self.speed
                steps = int(self._sim_accum)
                if steps > 0:
                    self._sim_accum -= steps
                    for _ in range(min(steps, 12)):
                        self.step_one_minute()

    def reset(self, agent_count: Optional[int] = None) -> None:
        with self._lock:
            if agent_count is not None:
                self.agent_count = max(1, min(len(self.all_specs), int(agent_count)))
            self.rng = random.Random(self.seed)
            self.sim_min = 0
            self._sim_accum = 0.0
            self.agents.clear()
            self.agent_order.clear()
            self.conversations.clear()
            self.recent_feed.clear()
            self._next_conv_id = 1
            self.conv_counts = {"template_smalltalk": 0, "template_news": 0, "llm_news": 0, "llm_dropped": 0}
            for spec in self._select_specs(self.agent_count):
                ag = Agent(spec, self.maze, self.embedder, self.rng)
                ag.daily_plan = ag.build_schedule(0, self.maze)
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

            # 1. Close finished conversations
            for cid, conv in list(self.conversations.items()):
                if self.sim_min >= conv.end_min:
                    for pname in conv.participants:
                        ag = self.agents.get(pname)
                        if ag and ag.active_conv_id == cid:
                            ag.chat_partner = None
                            ag.active_conv_id = None
                            self._refresh_label(ag)
                    del self.conversations[cid]

            # 2. Plans, movement
            for name in self.agent_order:
                ag = self.agents[name]
                if ag.plan_day != day_idx:
                    ag.daily_plan = ag.build_schedule(day_idx, self.maze)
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

            # 3. Daily LLM intents (batched) shortly after the day starts
            if self.llm.enabled:
                self._maybe_request_intents(day_idx, mod)

            # 4. Nightly reflection in code
            if mod >= 21 * 60 + 30:
                for name in self.agent_order:
                    ag = self.agents[name]
                    if ag.reflected_day != day_idx:
                        ag.reflected_day = day_idx
                        self._reflect(ag, day_idx)

            # 5. Encounters
            if self.sim_min % 3 == 0:
                self._check_encounters(mod, day_idx)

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
        if len(self.conversations) >= max(2, self.agent_count // 4):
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
                # walking past each other: only stop sometimes, unless there is news to share
                news = self._news_between(a, b)
                # People don't pass on news every time they meet: each topic is shared
                # with probability NEWS_SHARE_PROB, tuned so spread lands near the paper's
                # 52% (party) / 32% (mayor) instead of saturating at 100%.
                if news:
                    news = [t for t in news if self.rng.random() < self._share_prob(t, a, b)]
                if (a.path or b.path) and not news and self.rng.random() > 0.35:
                    continue
                self._start_conversation(a, b, day_idx, news)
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

    def _start_conversation(self, a: Agent, b: Agent, day_idx: int, news: List[str]) -> None:
        mod_hour = self._mod() // 60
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
        if news:
            turns, summary = self._template_news(a, b, news)
            kind = "news"
            self.conv_counts["template_news"] += 1
        else:
            turns, summary = self._template_smalltalk(a, b, rel)
            kind = "smalltalk"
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
            end_min=self.sim_min + (12 if news else 8),
            topics=list(news),
        )
        self.conversations[cid] = conv
        self._refresh_label(a)
        self._refresh_label(b)

        self.relationships.bump(a.name, b.name, 0.08 if news else 0.04)

        # Spread news immediately in code (diffusion never waits for the LLM)
        a.memory.add(summary, kind="chat", sim_min=self.sim_min, partner=b.name)
        b.memory.add(summary, kind="chat", sim_min=self.sim_min, partner=a.name)
        self._log_feed("chat", summary, [a.name, b.name])
        if "party" in news:
            for x, y in ((a, b), (b, a)):
                if not x.knows_party:
                    x.knows_party = True
                    x.party_invited_by = y.name
                    x.ensure_party_in_plan(day_idx)
        if "mayor" in news:
            for x, y in ((a, b), (b, a)):
                if not x.knows_mayor:
                    x.knows_mayor = True
                    x.mayor_heard_from = y.name

        # Escalate only news conversations to the LLM, within budgets
        if news and self.llm_conv_enabled and self.llm.enabled and self.llm.check_health():
            self.escalation_stats["considered"] += 1
            score = self.escalation.score(
                news=True,
                first_meeting=rel == "new",
                affinity=self.relationships.get(a.name, b.name),
                both_idle=not a.path and not b.path,
                social_hour=11 <= mod_hour <= 21,
            )
            if score >= self.escalation.THRESHOLD and self._llm_conv_allowed(a, b, day_idx):
                self.escalation_stats["escalated"] += 1
                self._enqueue_conversation(a, b, conv, day_idx)

    def _llm_conv_allowed(self, a: Agent, b: Agent, day_idx: int) -> bool:
        if a.llm_conv_days.get(day_idx, 0) >= self.llm_conv_per_agent_day:
            return False
        if b.llm_conv_days.get(day_idx, 0) >= self.llm_conv_per_agent_day:
            return False
        key_a = (b.name, day_idx)
        if a.llm_pair_days.get(key_a, 0) >= self.llm_conv_per_pair_day:
            return False
        return True

    def _enqueue_conversation(self, a: Agent, b: Agent, conv: ActiveConversation, day_idx: int) -> None:
        facts = []
        if "party" in conv.topics:
            facts.append(PARTY_FACT)
        if "mayor" in conv.topics:
            facts.append(MAYOR_FACT)
        teller = a
        if "party" in conv.topics and not a.knows_party:
            teller = b
        user = (
            f"Write a short friendly chat at {conv.sector}.\n"
            f"{a.name} ({a.role}) and {b.name} ({b.role}).\n"
            f"News being shared: {'; '.join(facts)}.\n"
            f"Give 3 turns alternating speakers, starting with the one who knows the news. "
            f"Each turn under 22 words, natural and in character."
        )
        # Order: speaker who tells the news first
        first = a if conv.turns and conv.turns[0]["speaker"] == a.name else b
        second = b if first is a else a

        def on_done(res: Optional[Dict[str, Any]]) -> None:
            with self._lock:
                live = self.conversations.get(conv.conv_id)
                if live is not conv:
                    conv.llm_state = "dropped"
                    return
                lines = []
                if res and isinstance(res.get("turns"), list):
                    for t in res["turns"][:3]:
                        if isinstance(t, dict):
                            t = t.get("text", "")
                        s = str(t).strip().strip('"')
                        s = re.sub(r"^[A-Z][a-z]+(\s[A-Z][a-z]+)?:\s*", "", s)
                        if s:
                            lines.append(s[:160])
                if len(lines) >= 2:
                    speakers = [first, second, first]
                    conv.turns = [{"speaker": speakers[i].name, "text": ln} for i, ln in enumerate(lines)]
                    conv.source = "llm"
                    conv.llm_state = "done"
                    self.conv_counts["llm_news"] += 1
                else:
                    conv.llm_state = "dropped"

        def on_drop(_reason: str) -> None:
            conv.llm_state = "dropped"
            self.conv_counts["llm_dropped"] += 1

        ok = self.llm.enqueue(
            priority=2,
            job_key=f"conv:{conv.conv_id}",
            job_type="conversation",
            system_prompt=SYSTEM_PREFIX,
            user_prompt=user,
            schema_name="conversation",
            schema=CONVERSATION_SCHEMA,
            max_tokens=130,
            callback=on_done,
            stale=lambda: self.conversations.get(conv.conv_id) is not conv or self.sim_min >= conv.end_min - 2,
            on_drop=on_drop,
        )
        if ok:
            conv.llm_state = "queued"
            a.llm_conv_days[day_idx] = a.llm_conv_days.get(day_idx, 0) + 1
            b.llm_conv_days[day_idx] = b.llm_conv_days.get(day_idx, 0) + 1
            a.llm_pair_days[(b.name, day_idx)] = a.llm_pair_days.get((b.name, day_idx), 0) + 1
            b.llm_pair_days[(a.name, day_idx)] = b.llm_pair_days.get((a.name, day_idx), 0) + 1
            # keep only today's pair counters
            for ag in (a, b):
                for k in [k for k in ag.llm_pair_days if k[1] < day_idx]:
                    del ag.llm_pair_days[k]
                for k in [k for k in ag.llm_conv_days if k < day_idx]:
                    del ag.llm_conv_days[k]

    # ------------------------------------------------------------------ daily intents (batched LLM)
    def _maybe_request_intents(self, day_idx: int, mod: int) -> None:
        pending = [
            self.agents[n] for n in self.agent_order
            if self.agents[n].intent_requested_day != day_idx
        ]
        if not pending or not self.llm.check_health():
            return
        for i in range(0, len(pending), self.intent_batch):
            batch = pending[i : i + self.intent_batch]
            self._enqueue_intent_batch(batch, day_idx)

    def _enqueue_intent_batch(self, batch: List[Agent], day_idx: int) -> None:
        dt = self.current_datetime()
        lines = []
        for k, ag in enumerate(batch, 1):
            focus = ag.currently.replace(ag.name, "").strip()[:90]
            known = []
            if ag.knows_party:
                known.append("knows about the Valentine's party")
            if ag.knows_mayor and ag.name != "Sam Moore":
                known.append("knows Sam is running for mayor")
            extra = f" ({', '.join(known)})" if known else ""
            lines.append(f"{k}. {ag.name}, {ag.role}: {focus}{extra}")
        user = (
            f"Today is {dt.strftime('%A %b %d')}. For each resident, write one short personal intention "
            f"for today (under 12 words), in the same order.\n" + "\n".join(lines)
        )
        names = [ag.name for ag in batch]

        def on_done(res: Optional[Dict[str, Any]]) -> None:
            if not res or not isinstance(res.get("intents"), list):
                return
            with self._lock:
                for ag_name, intent in zip(names, res["intents"]):
                    ag = self.agents.get(ag_name)
                    if ag is None or ag.plan_day != day_idx:
                        continue
                    txt = str(intent).strip()
                    txt = re.sub(r"^\d+[.)]\s*", "", txt)
                    txt = txt.replace(ag.name + ":", "").strip()[:120]
                    if txt:
                        ag.intent = txt
                        ag.intent_day = day_idx
                        ag.memory.add(f"{ag.name}'s intention for today: {txt}", "thought", self.sim_min, importance=5)

        def on_drop(_reason: str) -> None:
            with self._lock:
                for ag_name in names:
                    ag = self.agents.get(ag_name)
                    if ag is not None and ag.intent_requested_day == day_idx and ag.intent_day != day_idx:
                        ag.intent_requested_day = -1  # allow retry later today

        ok = self.llm.enqueue(
            priority=1,
            job_key=f"intent:{day_idx}:{names[0]}",
            job_type="daily_intent",
            system_prompt=SYSTEM_PREFIX,
            user_prompt=user,
            schema_name="intents",
            schema=INTENT_SCHEMA,
            max_tokens=40 + 28 * len(batch),
            callback=on_done,
            stale=lambda: self._day() != day_idx,
            on_drop=on_drop,
        )
        if ok:
            self.intent_batches += 1
            for ag in batch:
                ag.intent_requested_day = day_idx

    # ------------------------------------------------------------------ reflection (code)
    def _reflect(self, ag: Agent, day_idx: int) -> None:
        today = [n for n in ag.memory.nodes if n.created_min > self.sim_min - 16 * 60 and n.kind != "thought"]
        if len(today) < 2:
            return
        top = central_memories(today, top_k=2)
        bits = [n.description.rstrip(".") for n in top]
        topics = keywords(bits, self.embedder, top_k=6) if bits else []
        name_parts = {w.lower() for n in self.agent_order for w in n.split()}
        topics = [t for t in topics if t not in name_parts and t not in ("talk", "small", "made", "told")][:3]
        insight = f"Looking back on today, {ag.first_name} keeps thinking about: " + "; ".join(bits) + "."
        if topics:
            insight += " Themes: " + ", ".join(topics) + "."
        if ag.intent_day == day_idx and ag.intent:
            insight += f" Tomorrow: {ag.intent.rstrip('.')}."
        ag.memory.add(insight[:260], "thought", self.sim_min, importance=6)
        self._log_feed("thought", f"{ag.first_name} reflected on the day.", [ag.name])
        if self.llm_reflections and self.llm.enabled and self.llm.check_health():
            self._enqueue_reflection(ag, day_idx, bits)

    def _enqueue_reflection(self, ag: Agent, day_idx: int, bits: List[str]) -> None:
        user = (
            f"{ag.name} ({ag.role}) reflects on the day. Key moments: {'; '.join(b[:90] for b in bits)}.\n"
            f"Write one short first-person insight under 20 words."
        )

        def on_done(res: Optional[Dict[str, Any]]) -> None:
            if res and res.get("insight"):
                with self._lock:
                    ag.memory.add(str(res["insight"]).strip()[:180], "thought", self.sim_min, importance=7)

        self.llm.enqueue(
            priority=3,
            job_key=f"reflect:{ag.name}:{day_idx}",
            job_type="reflection",
            system_prompt=SYSTEM_PREFIX,
            user_prompt=user,
            schema_name="reflection",
            schema=REFLECTION_SCHEMA,
            max_tokens=60,
            callback=on_done,
            stale=lambda: self._day() != day_idx,
        )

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
                ag.ensure_party_in_plan(self._day())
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
        if res and res.get("reply"):
            return {"ok": True, "agent": agent_name, "reply": str(res["reply"]).strip(), "source": "llm"}
        fallback = f"I'm {act} at {sec}."
        if mems:
            fallback += " " + mems[0].description
        return {"ok": True, "agent": agent_name, "reply": fallback.strip(), "source": "template"}

    # ------------------------------------------------------------------ metrics / views
    def spread_metrics(self) -> List[Dict[str, Any]]:
        party = [n for n in self.agent_order if self.agents[n].knows_party]
        mayor = [n for n in self.agent_order if self.agents[n].knows_mayor]
        total = len(self.agent_order)
        return [
            {"id": "valentines_party", "label": "Valentine's Day Party", "count": len(party), "total": total, "agents": party},
            {"id": "mayoral_election", "label": "Sam's Mayoral Run", "count": len(mayor), "total": total, "agents": mayor},
        ]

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
                "attending_party": ag.knows_party,
                "party_invited_by": ag.party_invited_by,
                "knows_mayor": ag.knows_mayor,
                "plan": [b.to_dict() for b in ag.daily_plan],
                "memories": ag.memory.recent(14),
                "conversation": conv.to_dict(self.sim_min) if conv else None,
            }

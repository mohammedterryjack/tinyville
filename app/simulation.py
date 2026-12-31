"""Tinyville Simulation Engine — Jetson-adapted port of Stanford Smallville.

Derived from Park et al. (2023) Generative Agents (Apache-2.0).
Offloads embeddings, importance scoring, perception, A* movement, and task
decomposition from the LLM; uses grammar-constrained JSON over an async
non-blocking LLM worker queue for daily plans, conversations, and reflections.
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
from typing import Any, Dict, List, Optional, Tuple

from .embeddings import LocalEmbedder
from .llm import (
    CONVERSATION_SCHEMA,
    DAILY_PLAN_SCHEMA,
    INTERVIEW_SCHEMA,
    REFLECTION_SCHEMA,
    LocalLLMClient,
)
from .maze import Maze, Tile
from .memory import MemoryStream

START_DT = datetime(2023, 2, 13, 8, 15)  # Monday Feb 13, 2023 08:15 (Smallville Day 1 morning)

PUBLIC_HUBS = [
    "Hobbs Cafe",
    "Johnson Park",
    "The Rose and Crown Pub",
    "Oak Hill College",
    "The Willows Market and Pharmacy",
    "Harvey Oak Supply Store",
]

ACTIVITY_EMOJI_RULES = [
    (("sleep", "bed", "nap", "rest"), "😴"),
    (("coffee", "cafe", "breakfast", "tea", "espresso"), "☕"),
    (("lunch", "dinner", "eat", "cook", "meal", "food"), "🍽️"),
    (("party", "valentine", "celebrat", "decorat"), "🎉"),
    (("pub", "drink", "bar", "pint"), "🍺"),
    (("paint", "art", "draw", "sketch", "music", "guitar", "compos"), "🎨"),
    (("study", "read", "book", "write", "research", "lecture", "class", "college"), "📚"),
    (("shop", "market", "grocery", "supply", "pharmacy", "buy"), "🛒"),
    (("walk", "park", "jog", "stroll", "garden"), "🌳"),
    (("work", "counter", "open", "clean", "manag", "code", "program"), "💼"),
    (("talk", "chat", "meet", "discuss", "campaign", "mayor"), "💬"),
]


def pick_emoji(activity: str, fallback: str = "✨") -> str:
    low = activity.lower()
    for keys, emo in ACTIVITY_EMOJI_RULES:
        if any(k in low for k in keys):
            return emo
    return fallback


def parse_wake_sleep(lifestyle: str) -> Tuple[int, int]:
    low = lifestyle.lower()
    wake = 7
    sleep = 22
    m_wake = re.search(r"(?:awake|wake)s?\s*(?:up\s*)?(?:around\s*)?(\d{1,2})\s*(am|pm)", low)
    if m_wake:
        h = int(m_wake.group(1))
        if m_wake.group(2) == "pm" and h < 12:
            h += 12
        wake = max(5, min(10, h))
    m_bed = re.search(r"bed\s*(?:around\s*)?(\d{1,2})\s*(am|pm)", low)
    if m_bed:
        h = int(m_bed.group(1))
        if m_bed.group(2) == "pm" and h < 12:
            h += 12
        elif m_bed.group(2) == "am" and h == 12:
            h = 23
        sleep = max(20, min(23, h))
    return wake, sleep


@dataclass
class PlanBlock:
    start_min: int  # minutes from midnight (0..1439)
    duration_min: int
    sector: str
    activity: str
    emoji: str
    source: str = "rule"  # "rule" | "llm" | "invite"

    def to_dict(self) -> Dict[str, Any]:
        h, m = divmod(self.start_min % 1440, 60)
        return {
            "time": f"{h:02d}:{m:02d}",
            "start_min": self.start_min,
            "duration_min": self.duration_min,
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
    shared_event: str
    source: str  # "llm" | "rule" | "pending"
    end_min: int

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
            "shared_event": self.shared_event,
            "source": self.source,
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
        self.daily_plan_req: str = spec["daily_plan_req"]
        self.living_area: str = spec["living_area"]
        self.sprite: str = spec["sprite"]
        self.vision_r: int = int(spec.get("vision_r", 8))

        parts = self.living_area.split(":")
        self.home_sector = maze.resolve_sector(parts[1] if len(parts) > 1 else self.name)
        self.home_arena = parts[2] if len(parts) > 2 else None
        self.wake_hour, self.sleep_hour = parse_wake_sleep(self.lifestyle)

        sx, sy = spec["start_tile"]
        if not maze.is_walkable(sx, sy):
            sx, sy = maze.pick_tile(self.home_sector, self.home_arena, rng=rng)
        self.tile: Tile = (sx, sy)
        self.facing: str = "down"
        self.path: List[Tile] = []

        self.memory = MemoryStream(embedder)
        # Seed initial Smallville memories
        if self.currently:
            self.memory.add(self.currently, kind="event", sim_min=0, importance=8)
        for m in spec.get("initial_memories", []):
            self.memory.add(m, kind="event", sim_min=0)

        self.plan_day: int = -1
        self.llm_planned_day: int = -1
        self.reflected_day: int = -1
        self.daily_plan: List[PlanBlock] = []
        self.current_block_idx: int = -1
        self.current_activity: str = "waking up"
        self.current_emoji: str = "☀️"
        self.current_sector: str = self.home_sector

        self.chat_partner: Optional[str] = None
        self.active_conv_id: Optional[int] = None
        self.pair_cooldowns: Dict[str, int] = {}  # partner -> sim_min when cooldown ends
        self.attending_party: bool = "valentine" in self.currently.lower()
        self.party_invited_by: Optional[str] = "self" if self.attending_party else None

        # Known sectors from spatial memory + public hubs
        known = set(PUBLIC_HUBS)
        known.add(self.home_sector)
        for sec in (spec.get("spatial_memory", {}).get("the Ville", {}) or {}).keys():
            known.add(maze.resolve_sector(sec))
        self.known_sectors: List[str] = sorted(known)

        self.persona_prefix = (
            f"Name: {self.name} (age {self.age}). Traits: {self.innate}. "
            f"Role: {self.learned} Current focus: {self.currently}"
        )

    def is_asleep(self, minute_of_day: int) -> bool:
        h = minute_of_day // 60
        return h < self.wake_hour or h >= self.sleep_hour

    def build_rule_schedule(self, day_idx: int, maze: Maze, rng: random.Random) -> List[PlanBlock]:
        """Fast deterministic daily schedule respecting Smallville roles & hubs."""
        blocks: List[PlanBlock] = []
        req_low = (self.daily_plan_req + " " + self.learned + " " + self.currently).lower()

        # Morning routine at home
        blocks.append(PlanBlock(self.wake_hour * 60, 60, self.home_sector, "morning routine and breakfast", "🍳", "rule"))

        # Primary daytime role
        if "hobbs cafe" in req_low and ("owner" in req_low or "opens hobbs" in req_low):
            blocks.append(PlanBlock(8 * 60, 240, "Hobbs Cafe", "opening Hobbs Cafe and preparing for Valentine's party", "☕", "rule"))
            blocks.append(PlanBlock(12 * 60, 120, "Hobbs Cafe", "serving lunch customers and inviting everyone to the party", "🎉", "rule"))
            blocks.append(PlanBlock(14 * 60, 360, "Hobbs Cafe", "running Hobbs Cafe and decorating for Valentine's Day", "☕", "rule"))
        elif "rose and crown" in req_low and ("bartender" in req_low or "owner" in req_low or "pub" in req_low):
            blocks.append(PlanBlock(9 * 60, 150, "Hobbs Cafe", "having morning coffee at Hobbs Cafe", "☕", "rule"))
            blocks.append(PlanBlock(12 * 60, 180, "Johnson Park", "taking a midday stroll in Johnson Park", "🌳", "rule"))
            blocks.append(PlanBlock(15 * 60, 360, "The Rose and Crown Pub", "tending the bar at The Rose and Crown Pub", "🍺", "rule"))
        elif "pharmacy" in req_low or "willows market" in req_low:
            blocks.append(PlanBlock(8 * 60, 240, "The Willows Market and Pharmacy", "working the counter at The Willows Market", "🛒", "rule"))
            blocks.append(PlanBlock(12 * 60, 90, "Hobbs Cafe", "grabbing lunch and chatting at Hobbs Cafe", "☕", "rule"))
            blocks.append(PlanBlock(14 * 60, 240, "The Willows Market and Pharmacy", "helping customers at the pharmacy", "💼", "rule"))
        elif "supply store" in req_low or "harvey oak" in req_low:
            blocks.append(PlanBlock(8 * 60, 240, "Harvey Oak Supply Store", "working at Harvey Oak Supply Store", "💼", "rule"))
            blocks.append(PlanBlock(12 * 60, 90, "Hobbs Cafe", "lunch break at Hobbs Cafe", "☕", "rule"))
            blocks.append(PlanBlock(14 * 60, 240, "Harvey Oak Supply Store", "organizing shelves at the supply store", "💼", "rule"))
        elif "college" in req_low or "student" in req_low or "professor" in req_low or "music" in req_low:
            blocks.append(PlanBlock(9 * 60, 180, "Oak Hill College", "attending classes and studying at Oak Hill College", "📚", "rule"))
            blocks.append(PlanBlock(12 * 60, 90, "Hobbs Cafe", "coffee and lunch at Hobbs Cafe", "☕", "rule"))
            blocks.append(PlanBlock(14 * 60, 180, "Oak Hill College", "working on research and projects", "📚", "rule"))
        else:
            hub1 = rng.choice(["Hobbs Cafe", "Johnson Park", "The Willows Market and Pharmacy"])
            hub2 = rng.choice(["Johnson Park", "Oak Hill College", "Hobbs Cafe", self.home_sector])
            blocks.append(PlanBlock(9 * 60, 150, hub1, f"visiting {hub1} and catching up with neighbors", pick_emoji(hub1, "☕"), "rule"))
            blocks.append(PlanBlock(12 * 60, 120, "Hobbs Cafe", "having lunch at Hobbs Cafe", "🍽️", "rule"))
            blocks.append(PlanBlock(14 * 60, 180, hub2, f"spending the afternoon at {hub2}", pick_emoji(hub2, "🌳"), "rule"))

        # Evening socialising & dinner
        if day_idx >= 1 and self.attending_party:
            blocks.append(PlanBlock(17 * 60, 120, "Hobbs Cafe", "attending Isabella's Valentine's Day party!", "🎉", "invite"))
            blocks.append(PlanBlock(19 * 60, 120, "The Rose and Crown Pub", "evening drinks with friends", "🍺", "rule"))
        else:
            eve_hub = rng.choice(["The Rose and Crown Pub", "Johnson Park", "Hobbs Cafe", self.home_sector])
            blocks.append(PlanBlock(17 * 60, 150, eve_hub, f"evening time at {eve_hub}", pick_emoji(eve_hub, "🍽️"), "rule"))
            blocks.append(PlanBlock(20 * 60, 120, self.home_sector, "winding down at home", "📖", "rule"))

        blocks.append(PlanBlock(self.sleep_hour * 60, 480, self.home_sector, "sleeping", "😴", "rule"))
        blocks.sort(key=lambda b: b.start_min)
        return blocks

    def ensure_party_in_plan(self) -> None:
        if any(b.source == "invite" for b in self.daily_plan):
            return
        self.daily_plan.append(
            PlanBlock(17 * 60, 120, "Hobbs Cafe", "attending Isabella's Valentine's Day party!", "🎉", "invite")
        )
        self.daily_plan.sort(key=lambda b: b.start_min)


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
        self.llm = llm_client if llm_client is not None else LocalLLMClient()
        self.seed = seed
        self.rng = random.Random(seed)
        self._lock = threading.RLock()

        self.all_specs: List[Dict[str, Any]] = json.loads(
            (self.data_dir / "personas_n25.json").read_text(encoding="utf-8")
        )
        default_n = int(os.environ.get("DEFAULT_AGENTS", "25"))
        self.agent_count = max(1, min(len(self.all_specs), agent_count or default_n))

        self.agents: Dict[str, Agent] = {}
        self.agent_order: List[str] = []
        self.sim_min: int = 0  # minutes elapsed since START_DT (Feb 13, 2023 06:00)
        self.speed: float = float(os.environ.get("DEFAULT_SPEED", "2"))  # sim-min per real sec
        self.paused: bool = False
        self._sim_accum: float = 0.0

        self.conversations: Dict[int, ActiveConversation] = {}
        self.recent_feed: List[Dict[str, Any]] = []
        self._next_conv_id = 1
        self.tracked_topics: List[Dict[str, Any]] = [
            {"id": "valentines_party", "label": "Valentine's Day Party", "keywords": ("valentine", "party")},
            {"id": "mayoral_election", "label": "Sam's Mayoral Run", "keywords": ("mayor",)},
        ]

        self._stop = False
        self._ticker_thread: Optional[threading.Thread] = None
        self.reset(self.agent_count)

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
            time.sleep(0.2)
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
                    for _ in range(min(steps, 10)):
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
            for spec in self.all_specs[: self.agent_count]:
                ag = Agent(spec, self.maze, self.embedder, self.rng)
                ag.daily_plan = ag.build_rule_schedule(0, self.maze, self.rng)
                ag.plan_day = 0
                self.agents[ag.name] = ag
                self.agent_order.append(ag.name)
            self._log_feed("system", f"Tinyville started with {self.agent_count} residents on Feb 13, 2023 at 06:00.")

    def current_datetime(self) -> datetime:
        return START_DT + timedelta(minutes=self.sim_min)

    def _log_feed(self, kind: str, text: str, participants: Optional[List[str]] = None) -> None:
        dt = self.current_datetime()
        self.recent_feed.append({
            "time": dt.strftime("%a %H:%M"),
            "sim_min": self.sim_min,
            "kind": kind,
            "text": text,
            "participants": participants or [],
        })
        if len(self.recent_feed) > 80:
            self.recent_feed = self.recent_feed[-80:]

    def step_sim(self, minutes: int) -> None:
        with self._lock:
            for _ in range(minutes):
                self.step_one_minute()

    def step_one_minute(self) -> None:
        """Advance simulation by 1 sim-minute (non-blocking)."""
        with self._lock:
            self.sim_min += 1
            dt = self.current_datetime()
            day_idx = (dt.date() - START_DT.date()).days
            mod = dt.hour * 60 + dt.minute

            # 1. Close finished conversations
            for cid, conv in list(self.conversations.items()):
                if self.sim_min >= conv.end_min:
                    for pname in conv.participants:
                        ag = self.agents.get(pname)
                        if ag and ag.active_conv_id == cid:
                            ag.chat_partner = None
                            ag.active_conv_id = None
                    del self.conversations[cid]

            # 2. Update each agent's plan, movement, and reflection
            for name in self.agent_order:
                ag = self.agents[name]

                # Daily plan rollover
                if ag.plan_day != day_idx:
                    ag.daily_plan = ag.build_rule_schedule(day_idx, self.maze, self.rng)
                    ag.plan_day = day_idx
                    ag.current_block_idx = -1

                # Enqueue 1 LLM daily plan per agent per day near wake-up
                if ag.llm_planned_day != day_idx and mod >= ag.wake_hour * 60 and mod <= ag.wake_hour * 60 + 90:
                    ag.llm_planned_day = day_idx
                    self._enqueue_daily_plan(ag, day_idx)

                # If currently chatting, stay put
                if ag.chat_partner is not None:
                    ag.current_emoji = "💬"
                    continue

                # Pick active plan block for current minute of day
                b_idx = 0
                for i, b in enumerate(ag.daily_plan):
                    if b.start_min <= mod:
                        b_idx = i
                if b_idx != ag.current_block_idx and ag.daily_plan:
                    ag.current_block_idx = b_idx
                    blk = ag.daily_plan[b_idx]
                    ag.current_activity = blk.activity
                    ag.current_emoji = blk.emoji
                    target = self.maze.pick_tile(blk.sector, rng=self.rng)
                    ag.path = self.maze.find_path(ag.tile, target)
                    if ag.path and ag.path[0] == ag.tile:
                        ag.path.pop(0)
                    # Record salient activity transitions in memory
                    if blk.activity != "sleeping" and blk.source != "rule" or "party" in blk.activity.lower():
                        ag.memory.add(f"{ag.name} is {blk.activity} at {blk.sector}.", "event", self.sim_min)

                # Walk 3 tiles per sim-minute (~walking speed across Smallville)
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

                info = self.maze.tile_info(ag.tile[0], ag.tile[1])
                if info["sector"]:
                    ag.current_sector = info["sector"]

                # Nightly / high-importance reflection (at most once per sim-day)
                if ag.reflected_day != day_idx and (mod >= 21 * 60 or ag.memory.importance_accumulator >= 140):
                    ag.reflected_day = day_idx
                    ag.memory.importance_accumulator = 0
                    self._enqueue_reflection(ag)

            # 3. Perception & social encounters (every 3 sim-minutes)
            if self.sim_min % 3 == 0:
                self._check_encounters(mod, day_idx)

    def _check_encounters(self, mod: int, day_idx: int) -> None:
        awake = [
            self.agents[n]
            for n in self.agent_order
            if not self.agents[n].is_asleep(mod) and self.agents[n].chat_partner is None
        ]
        # Limit concurrent conversations to keep town lively without crowding LLM queue
        if len(self.conversations) >= max(2, self.agent_count // 5):
            return

        self.rng.shuffle(awake)
        for i in range(len(awake)):
            a = awake[i]
            if a.chat_partner is not None:
                continue
            for j in range(i + 1, len(awake)):
                b = awake[j]
                if b.chat_partner is not None:
                    continue
                if a.pair_cooldowns.get(b.name, 0) > self.sim_min:
                    continue
                dist = abs(a.tile[0] - b.tile[0]) + abs(a.tile[1] - b.tile[1])
                same_public = (a.current_sector == b.current_sector) and (a.current_sector in PUBLIC_HUBS)
                if dist <= 5 or (same_public and dist <= 18):
                    self._start_conversation(a, b, day_idx)
                    break

    def _start_conversation(self, a: Agent, b: Agent, day_idx: int) -> None:
        cid = self._next_conv_id
        self._next_conv_id += 1
        a.chat_partner = b.name
        b.chat_partner = a.name
        a.active_conv_id = cid
        b.active_conv_id = cid
        a.path = []
        b.path = []
        a.pair_cooldowns[b.name] = self.sim_min + 55
        b.pair_cooldowns[a.name] = self.sim_min + 55

        # Face each other
        if b.tile[0] >= a.tile[0]:
            a.facing, b.facing = "right", "left"
        else:
            a.facing, b.facing = "left", "right"

        # Immediate non-blocking rule-based turns (upgraded by LLM when worker finishes)
        turns, summary, shared_event = self._rule_conversation(a, b)
        conv = ActiveConversation(
            conv_id=cid,
            participants=(a.name, b.name),
            sector=a.current_sector or "Smallville",
            started_min=self.sim_min,
            turns=turns,
            summary=summary,
            shared_event=shared_event,
            source="pending" if self.llm.enabled and self.llm.healthy else "rule",
            end_min=self.sim_min + 12,
        )
        self.conversations[cid] = conv

        if self.llm.enabled and self.llm.check_health():
            self._enqueue_conversation(a, b, conv, day_idx)
        else:
            self._commit_conversation_memories(a, b, summary, shared_event, day_idx)

    def _rule_conversation(self, a: Agent, b: Agent) -> Tuple[List[Dict[str, str]], str, str]:
        """Fast fallback conversation that propagates high-salience memories."""
        # Pick the highest-importance recent memory from either agent to share
        a_top = sorted(a.memory.nodes, key=lambda n: (n.importance, n.created_min), reverse=True)[:1]
        b_top = sorted(b.memory.nodes, key=lambda n: (n.importance, n.created_min), reverse=True)[:1]
        shared = ""
        if a.attending_party and not b.attending_party:
            t1 = f"Hi {b.first_name}! Are you coming to the Valentine's Day party at Hobbs Cafe on Feb 14 at 5pm?"
            t2 = f"Oh, thanks for telling me {a.first_name}! I'd love to come to the Valentine's Day party at Hobbs Cafe!"
            summary = f"{a.name} invited {b.name} to Isabella's Valentine's Day party at Hobbs Cafe on Feb 14 at 5pm."
            shared = "Valentine's Day party at Hobbs Cafe on Feb 14 at 5pm"
        elif b.attending_party and not a.attending_party:
            t1 = f"Hey {a.first_name}, did you hear about the Valentine's Day party at Hobbs Cafe on Feb 14 at 5pm?"
            t2 = f"No! That sounds wonderful, {b.first_name} — I'll definitely stop by Hobbs Cafe!"
            summary = f"{b.name} told {a.name} about the Valentine's Day party at Hobbs Cafe on Feb 14 at 5pm."
            shared = "Valentine's Day party at Hobbs Cafe on Feb 14 at 5pm"
        else:
            topic_a = a_top[0].description[:90] if a_top else a.current_activity
            topic_b = b_top[0].description[:90] if b_top else b.current_activity
            t1 = f"Hey {b.first_name}! Good seeing you at {a.current_sector}. I've been busy with {a.current_activity}."
            t2 = f"Hi {a.first_name}! Same here — just {b.current_activity}. Hope your day goes well!"
            summary = f"{a.name} and {b.name} chatted at {a.current_sector} about {topic_a[:50]} and {topic_b[:50]}."
            if "mayor" in (topic_a + " " + topic_b).lower():
                shared = "Sam Moore is considering running for mayor in the local election."
        return [{"speaker": a.name, "text": t1}, {"speaker": b.name, "text": t2}], summary, shared

    def _commit_conversation_memories(
        self, a: Agent, b: Agent, summary: str, shared_event: str, day_idx: int
    ) -> None:
        text = summary
        if shared_event and shared_event.lower() not in summary.lower():
            text = f"{summary} ({shared_event})"
        a.memory.add(text, kind="chat", sim_min=self.sim_min, partner=b.name)
        b.memory.add(text, kind="chat", sim_min=self.sim_min, partner=a.name)
        self._log_feed("chat", text, [a.name, b.name])

        low = text.lower()
        if "valentine" in low and "party" in low:
            if not a.attending_party:
                a.attending_party = True
                a.party_invited_by = b.name
                if day_idx >= 1:
                    a.ensure_party_in_plan()
            if not b.attending_party:
                b.attending_party = True
                b.party_invited_by = a.name
                if day_idx >= 1:
                    b.ensure_party_in_plan()

    def _enqueue_daily_plan(self, ag: Agent, day_idx: int) -> None:
        dt = self.current_datetime()
        mems = ag.memory.retrieve(f"daily plan goals for {dt.strftime('%A %B %d')}", self.sim_min, top_k=4)
        mem_txt = "; ".join(m.description[:110] for m in mems)
        sectors_txt = ", ".join(ag.known_sectors[:10])
        sys_p = "You plan a Smallville resident's day. Output strict JSON only. Keep activities under 8 words."
        usr_p = (
            f"{ag.persona_prefix}\n"
            f"Date: {dt.strftime('%A, %B %d, %Y')}. Wake: {ag.wake_hour}:00, Sleep: {ag.sleep_hour}:00.\n"
            f"Routine: {ag.daily_plan_req}\n"
            f"Relevant memories: {mem_txt}\n"
            f"Valid sectors: {sectors_txt}\n"
            "Return 5-6 chronological blocks covering wake to sleep."
        )

        def on_done(res: Optional[Dict[str, Any]]) -> None:
            if not res or not isinstance(res.get("blocks"), list):
                return
            new_blocks: List[PlanBlock] = []
            for raw in res["blocks"]:
                try:
                    h = max(5, min(23, int(raw["hour"])))
                    dur = max(30, min(360, int(raw["duration_min"])))
                    sec = self.maze.resolve_sector(str(raw["sector"]))
                    act = str(raw["activity"]).strip()[:80]
                    emo = str(raw.get("emoji") or pick_emoji(act)).strip()[:4] or pick_emoji(act)
                    if act:
                        new_blocks.append(PlanBlock(h * 60, dur, sec, act, emo, "llm"))
                except Exception:
                    continue
            if len(new_blocks) < 3:
                return
            new_blocks.append(PlanBlock(ag.sleep_hour * 60, 480, ag.home_sector, "sleeping", "😴", "llm"))
            new_blocks.sort(key=lambda b: b.start_min)
            with self._lock:
                if ag.plan_day == day_idx:
                    ag.daily_plan = new_blocks
                    if day_idx >= 1 and ag.attending_party:
                        ag.ensure_party_in_plan()
                    ag.current_block_idx = -1

        self.llm.enqueue(
            priority=2,
            job_key=f"plan:{ag.name}:{day_idx}",
            job_type="daily_plan",
            system_prompt=sys_p,
            user_prompt=usr_p,
            schema_name="daily_plan",
            schema=DAILY_PLAN_SCHEMA,
            max_tokens=360,
            callback=on_done,
        )

    def _enqueue_conversation(self, a: Agent, b: Agent, conv: ActiveConversation, day_idx: int) -> None:
        dt = self.current_datetime()
        mems_a = a.memory.retrieve(f"talking with {b.name} at {conv.sector}", self.sim_min, top_k=4)
        mems_b = b.memory.retrieve(f"talking with {a.name} at {conv.sector}", self.sim_min, top_k=4)
        sys_p = (
            "You simulate a brief, natural conversation between two Smallville residents. "
            "Output strict JSON only. Keep each turn under 20 words."
        )
        usr_p = (
            f"Time: {dt.strftime('%a %b %d %H:%M')}. Place: {conv.sector}.\n"
            f"Resident 1 ({a.name}): {a.persona_prefix}\n"
            f"{a.name} memories: {'; '.join(m.description[:100] for m in mems_a)}\n"
            f"Resident 2 ({b.name}): {b.persona_prefix}\n"
            f"{b.name} memories: {'; '.join(m.description[:100] for m in mems_b)}\n"
            f"Write 3 short turns between {a.name} and {b.name}, a 1-sentence summary using their real names (never A or B), and shared_event (empty string if none)."
        )

        def on_done(res: Optional[Dict[str, Any]]) -> None:
            with self._lock:
                if res and isinstance(res.get("turns"), list) and res["turns"]:
                    turns = [
                        {"speaker": str(t.get("speaker", a.name))[:40], "text": str(t.get("text", ""))[:160]}
                        for t in res["turns"][:4]
                        if str(t.get("text", "")).strip()
                    ]
                    if turns:
                        conv.turns = turns
                        conv.summary = str(res.get("summary") or conv.summary)[:240]
                        conv.shared_event = str(res.get("shared_event") or "")[:160]
                        conv.source = "llm"
                        conv.end_min = max(conv.end_min, self.sim_min + 8)
                else:
                    conv.source = "rule"
                self._commit_conversation_memories(a, b, conv.summary, conv.shared_event, day_idx)

        self.llm.enqueue(
            priority=1,
            job_key=f"conv:{conv.conv_id}",
            job_type="conversation",
            system_prompt=sys_p,
            user_prompt=usr_p,
            schema_name="conversation",
            schema=CONVERSATION_SCHEMA,
            max_tokens=340,
            callback=on_done,
        )

    def _enqueue_reflection(self, ag: Agent) -> None:
        recent = ag.memory.nodes[-8:]
        if len(recent) < 3:
            return
        mem_txt = "\n".join(f"- {m.description[:110]}" for m in recent)
        sys_p = "You synthesize 1-2 short personal reflections for a Smallville resident. Strict JSON only."
        usr_p = f"{ag.persona_prefix}\nRecent experiences:\n{mem_txt}\nReturn 2 brief insights (under 18 words each)."

        def on_done(res: Optional[Dict[str, Any]]) -> None:
            if not res or not isinstance(res.get("insights"), list):
                return
            with self._lock:
                for ins in res["insights"][:2]:
                    txt = str(ins).strip()[:180]
                    if txt:
                        ag.memory.add(txt, kind="thought", sim_min=self.sim_min, importance=7)
                        self._log_feed("thought", f"{ag.first_name} reflected: {txt}", [ag.name])

        self.llm.enqueue(
            priority=3,
            job_key=f"reflect:{ag.name}:{ag.reflected_day}",
            job_type="reflection",
            system_prompt=sys_p,
            user_prompt=usr_p,
            schema_name="reflection",
            schema=REFLECTION_SCHEMA,
            max_tokens=160,
            callback=on_done,
        )

    def whisper(self, agent_name: str, text: str) -> Dict[str, Any]:
        with self._lock:
            ag = self.agents.get(agent_name)
            if not ag:
                return {"ok": False, "error": "agent not found"}
            clean = text.strip()[:220]
            if not clean:
                return {"ok": False, "error": "empty whisper"}
            ag.memory.add(clean, kind="event", sim_min=self.sim_min, importance=9)
            self._log_feed("whisper", f"Whispered to {ag.first_name}: {clean}", [ag.name])
            return {"ok": True, "agent": ag.name, "memory": clean}

    def interview(self, agent_name: str, question: str) -> Dict[str, Any]:
        with self._lock:
            ag = self.agents.get(agent_name)
            if not ag:
                return {"ok": False, "error": "agent not found"}
            mems = ag.memory.retrieve(question, self.sim_min, top_k=5)
            mem_txt = "; ".join(m.description[:110] for m in mems)
            dt = self.current_datetime().strftime("%a %b %d %H:%M")
            prefix = ag.persona_prefix
            act = ag.current_activity
            sec = ag.current_sector

        sys_p = f"You are {agent_name} in Smallville. Answer in character in 1-2 short sentences. Strict JSON only."
        usr_p = f"{prefix}\nTime: {dt}. Currently {act} at {sec}.\nMemories: {mem_txt}\nQuestion: {question.strip()[:200]}"
        res = self.llm.call_sync("interview", sys_p, usr_p, "interview", INTERVIEW_SCHEMA, max_tokens=140)
        if res and res.get("reply"):
            reply = str(res["reply"]).strip()
            source = "llm"
        else:
            reply = f"I'm currently {act} at {sec}. {mems[0].description if mems else ''}".strip()
            source = "rule"
        return {"ok": True, "agent": agent_name, "reply": reply, "source": source}

    def spread_metrics(self) -> List[Dict[str, Any]]:
        out = []
        for t in self.tracked_topics:
            knowers = [n for n in self.agent_order if self.agents[n].memory.knows_topic(t["keywords"])]
            out.append({
                "id": t["id"],
                "label": t["label"],
                "count": len(knowers),
                "total": len(self.agent_order),
                "agents": knowers,
            })
        return out

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            dt = self.current_datetime()
            sim_hours = max(1 / 60.0, self.sim_min / 60.0)
            llm_s = self.llm.stats()
            llm_s["calls_per_sim_hour"] = round(llm_s["total_calls"] / sim_hours, 2)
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
                    "attending_party": ag.attending_party,
                })
            return {
                "sim_min": self.sim_min,
                "day": (dt.date() - START_DT.date()).days + 1,
                "datetime": dt.strftime("%a, %b %d · %H:%M"),
                "hour": dt.hour + dt.minute / 60.0,
                "paused": self.paused,
                "speed": self.speed,
                "agent_count": self.agent_count,
                "agents": agents_out,
                "conversations": [c.to_dict(self.sim_min) for c in self.conversations.values()],
                "spread": self.spread_metrics(),
                "feed": self.recent_feed[-20:][::-1],
                "llm": llm_s,
                "embedder": {
                    "backend": self.embedder.backend,
                    "cache_hits": self.embedder.cache_hits,
                    "cache_misses": self.embedder.cache_misses,
                },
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
                "attending_party": ag.attending_party,
                "party_invited_by": ag.party_invited_by,
                "plan": [b.to_dict() for b in ag.daily_plan],
                "memories": ag.memory.recent(16),
                "conversation": conv.to_dict(self.sim_min) if conv else None,
            }

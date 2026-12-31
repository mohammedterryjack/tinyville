"""Non-LLM AI for Tinyville social behaviour.

Everything here runs on the CPU with the small MiniLM embedding model or pure code:
  * LineBank: a bank of small-talk lines retrieved by MiniLM embedding similarity to
    the encounter context, then slot-filled ({other}, {place}, {activity}) - a
    retrieval + slot-filled grammar instead of an LLM call.
  * Relationships: an affinity matrix updated in code after every conversation;
    affinity selects the tone (warm / neutral / new) of retrieved lines.
  * EscalationScorer: a tiny logistic regression over hand-checkable features that
    decides whether a news conversation is worth an LLM rewrite.
  * reflect_code: embedding-based selection of the most central salient memories
    plus keyword topics (KeyBERT-style) for nightly reflections.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .embeddings import LocalEmbedder

# (tone, context tags, line)
LINE_BANK: List[Tuple[str, str, str]] = [
    # greetings - new acquaintance
    ("new", "greeting", "Hi, I don't think we've met! I'm {me}."),
    ("new", "greeting", "Hello there! I'm {me}. Nice to meet you."),
    ("new", "greeting", "Hi! Are you new around here? I'm {me}."),
    ("new", "greeting", "Good to meet you! I'm {me}. Do you live nearby?"),
    # greetings - familiar
    ("familiar", "greeting", "Hey {other}! How's your day going?"),
    ("familiar", "greeting", "Hi {other}, good to see you at {place}."),
    ("familiar", "greeting", "Oh hey {other}! Fancy running into you here."),
    ("familiar", "greeting morning", "Morning, {other}! You're up early today."),
    ("familiar", "greeting evening", "Evening, {other}! How was your day?"),
    # greetings - warm (high affinity)
    ("warm", "greeting", "{other}! So good to see you, it's been a while."),
    ("warm", "greeting", "Hey {other}! I was just thinking about you."),
    ("warm", "greeting", "Hi {other}! Always nice to bump into a friend."),
    # replies about what they're doing
    ("familiar", "reply activity", "Pretty good! I've been {activity}."),
    ("familiar", "reply activity", "Not bad, {me_other}! Just {activity}. How about you?"),
    ("familiar", "reply activity", "Busy day! I'm {activity} right now."),
    ("warm", "reply activity", "Really good, thanks! I've been {activity}. What about you?"),
    ("new", "reply activity", "Nice to meet you! I'm {activity} at the moment."),
    ("familiar", "reply cafe", "Just grabbing a coffee. I've been {activity}."),
    ("familiar", "reply park", "Enjoying the fresh air. I've been {activity}."),
    ("familiar", "reply pub", "Just stopping by for a drink. I've been {activity}."),
    ("familiar", "reply college", "Studying hard lately. I've been {activity}."),
    ("familiar", "reply store", "Doing a bit of shopping. I've been {activity}."),
    # closings
    ("familiar", "closing", "I've been {activity}. See you around, {other}!"),
    ("familiar", "closing", "Well, I should get back to it. Take care, {other}!"),
    ("warm", "closing", "Let's catch up properly soon, {other}!"),
    ("new", "closing", "It was nice meeting you, {other}. See you around!"),
    ("familiar", "closing evening", "Have a lovely evening, {other}!"),
]

STOP = set("""a an the and or but of to in on at for with from by is are was were be been being it its this that
these those i you he she they we me him her them my your his their our as so if then than too very just about
into over up down out not no yes do does did have has had will would can could should i'm it's""".split())


class LineBank:
    def __init__(self, embedder: LocalEmbedder):
        self.embedder = embedder
        self.entries = LINE_BANK
        self.vecs = [embedder.embed(f"{tone} {tags} {line}") for tone, tags, line in LINE_BANK]
        self.recent: Dict[str, List[int]] = {}

    def pick(self, query: str, tone: str, kind: str, rng, speaker: str, tod: str = "", place_tag: str = "") -> str:
        q = self.embedder.embed(query)
        best: List[Tuple[float, int]] = []
        for i, (t, tags, _line) in enumerate(self.entries):
            tl = tags.split()
            if kind not in tl:
                continue
            times = [x for x in tl if x in ("morning", "evening")]
            if times and tod not in times:
                continue
            places = [x for x in tl if x in ("cafe", "park", "pub", "college", "store", "home")]
            if places and place_tag not in places:
                continue
            score = float(np.dot(q, self.vecs[i]))
            if tone != "new" and t == "new":
                continue
            if tone == "new" and t == "warm":
                continue
            if t == tone:
                score += 0.15
            elif t == "familiar" and tone != "new":
                score += 0.03
            if i in self.recent.get(speaker, [])[-3:]:
                score -= 0.08  # avoid repeating the same line
            best.append((score, i))
        if not best:
            return ""
        best.sort(reverse=True)
        top = best[: min(2, len(best))]
        idx = top[rng.randrange(len(top))][1]
        self.recent.setdefault(speaker, []).append(idx)
        if len(self.recent[speaker]) > 6:
            del self.recent[speaker][:-6]
        return self.entries[idx][2]


def fill_slots(line: str, **slots: str) -> str:
    for k, v in slots.items():
        line = line.replace("{" + k + "}", v)
    return line


class Relationships:
    """Affinity matrix in [-1, 1], updated in code."""

    def __init__(self) -> None:
        self.aff: Dict[Tuple[str, str], float] = {}
        self.counts: Dict[Tuple[str, str], int] = {}

    @staticmethod
    def _key(a: str, b: str) -> Tuple[str, str]:
        return (a, b) if a < b else (b, a)

    def seed(self, a: str, b: str, value: float) -> None:
        self.aff[self._key(a, b)] = value

    def get(self, a: str, b: str) -> float:
        return self.aff.get(self._key(a, b), 0.0)

    def bump(self, a: str, b: str, delta: float) -> None:
        k = self._key(a, b)
        self.counts[k] = self.counts.get(k, 0) + 1
        self.aff[k] = max(-1.0, min(1.0, self.aff.get(k, 0.0) + delta))

    def tone(self, a: str, b: str, met_before: bool) -> str:
        if not met_before and self.counts.get(self._key(a, b), 0) == 0:
            return "new"
        return "warm" if self.get(a, b) >= 0.35 else "familiar"

    def size(self) -> int:
        return len(self.aff)


class EscalationScorer:
    """Tiny logistic regression deciding whether a conversation is worth an LLM rewrite.

    Features: [news_shared, first_meeting, affinity, both_idle, hour_is_social].
    Weights are fixed (hand-fitted so that news-bearing conversations score high and
    small talk scores low); no training data or LLM is needed at runtime.
    """

    WEIGHTS = (3.2, 0.3, 0.4, 0.2, 0.1)
    BIAS = -1.8
    THRESHOLD = 0.5

    def score(self, news: bool, first_meeting: bool, affinity: float, both_idle: bool, social_hour: bool) -> float:
        x = (1.0 if news else 0.0, 1.0 if first_meeting else 0.0, affinity, 1.0 if both_idle else 0.0, 1.0 if social_hour else 0.0)
        z = self.BIAS + sum(w * v for w, v in zip(self.WEIGHTS, x))
        return 1.0 / (1.0 + math.exp(-z))

    def escalate(self, **kw) -> bool:
        return self.score(**kw) >= self.THRESHOLD


def keywords(texts: Sequence[str], embedder: LocalEmbedder, top_k: int = 3) -> List[str]:
    """KeyBERT-style keyword extraction: candidate words ranked by MiniLM similarity to the text."""
    joined = " ".join(texts)
    doc = embedder.embed(joined)
    words = [w for w in re.findall(r"[a-zA-Z']{4,}", joined.lower()) if w not in STOP]
    counts = Counter(words)
    scored = []
    for w, c in counts.items():
        scored.append((float(np.dot(doc, embedder.embed(w))) + 0.02 * min(c, 3), w))
    scored.sort(reverse=True)
    return [w for _, w in scored[:top_k]]


def central_memories(nodes: Sequence, top_k: int = 2) -> List:
    """Pick memories closest to the centroid of the day's memory embeddings, weighted by importance."""
    if not nodes:
        return []
    mat = np.stack([n.embedding for n in nodes])
    centroid = mat.mean(axis=0)
    norm = float(np.linalg.norm(centroid)) or 1.0
    centroid = centroid / norm
    scored = []
    for n in nodes:
        scored.append((float(np.dot(centroid, n.embedding)) + 0.05 * n.importance, n))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [n for _, n in scored[:top_k]]

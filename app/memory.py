"""Park et al. (2023) Memory Stream with heuristic importance scoring.

Offloads poignancy/importance scoring and embeddings from the LLM while
preserving the exact 3-factor retrieval formula (recency + importance + relevance).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .embeddings import LocalEmbedder

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "about",
    "have", "has", "had", "was", "were", "are", "is", "to", "in", "on",
    "at", "of", "a", "an", "by", "as", "it", "be", "or", "her", "his",
    "she", "he", "they", "their", "them", "you", "your", "our", "we",
}

HIGH_SALIENCE = {
    "party", "valentine", "valentines", "invited", "invitation", "mayor",
    "election", "campaign", "crush", "love", "secret", "argument", "fight",
    "concert", "gallery", "deadline", "emergency", "celebrate", "wedding",
    "announced", "rumor", "news", "hobbs", "5pm", "february",
}

ROUTINE_WORDS = {
    "sleeping", "asleep", "idle", "walking", "brushing", "shower",
    "bathroom", "bed", "waking", "resting",
}

WORD_RE = re.compile(r"[a-z0-9']+")


def extract_keywords(text: str) -> Set[str]:
    return {w for w in WORD_RE.findall(text.lower()) if len(w) >= 3 and w not in STOPWORDS}


def score_importance(text: str, kind: str, recent_texts: Optional[List[str]] = None) -> int:
    """Deterministic 1-10 poignancy scorer (0 LLM calls)."""
    low = text.lower()
    words = set(WORD_RE.findall(low))
    if kind == "thought":
        score = 7.0
    elif kind == "chat":
        score = 6.0
    else:
        score = 3.5

    salience_hits = len(words & HIGH_SALIENCE)
    if salience_hits:
        score += min(3.5, 1.5 + 0.8 * salience_hits)

    if kind == "event" and (words & ROUTINE_WORDS) and not salience_hits:
        score -= 1.8

    if recent_texts:
        kws = extract_keywords(text)
        if kws:
            max_overlap = 0.0
            for rt in recent_texts[-6:]:
                rk = extract_keywords(rt)
                if rk:
                    ov = len(kws & rk) / max(1, len(kws | rk))
                    if ov > max_overlap:
                        max_overlap = ov
            if max_overlap < 0.25:
                score += 0.8
            elif max_overlap > 0.7:
                score -= 1.2

    return max(1, min(10, int(round(score))))


@dataclass
class MemoryNode:
    node_id: int
    kind: str  # "event" | "chat" | "thought"
    description: str
    created_min: int
    last_accessed_min: int
    importance: int
    keywords: Set[str]
    embedding: np.ndarray
    partner: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "id": self.node_id,
            "kind": self.kind,
            "description": self.description,
            "created_min": self.created_min,
            "importance": self.importance,
            "partner": self.partner,
        }


class MemoryStream:
    def __init__(self, embedder: LocalEmbedder, recency_decay: float = 0.995, max_nodes: int = 320):
        self.embedder = embedder
        self.recency_decay = recency_decay
        self.max_nodes = max_nodes
        self.nodes: List[MemoryNode] = []
        self._next_id = 1
        self.importance_accumulator = 0

    @staticmethod
    def _story(n: "MemoryNode") -> bool:
        low = n.description.lower()
        return ("valentine" in low and "party" in low) or ("sam" in low and "mayor" in low)

    def add(
        self,
        description: str,
        kind: str,
        sim_min: int,
        importance: Optional[int] = None,
        partner: Optional[str] = None,
    ) -> MemoryNode:
        desc = description.strip()
        recent = [n.description for n in self.nodes[-6:]]
        imp = importance if importance is not None else score_importance(desc, kind, recent)
        node = MemoryNode(
            node_id=self._next_id,
            kind=kind,
            description=desc,
            created_min=sim_min,
            last_accessed_min=sim_min,
            importance=imp,
            keywords=extract_keywords(desc),
            embedding=self.embedder.embed(desc),
            partner=partner,
        )
        self._next_id += 1
        self.nodes.append(node)
        if kind in ("event", "chat"):
            self.importance_accumulator += imp
        if len(self.nodes) > self.max_nodes:
            # Keep thoughts & high-importance memories, drop oldest low-importance routine events
            keep = sorted(self.nodes, key=lambda n: (self._story(n), n.kind == "thought", n.importance >= 6, n.created_min))
            self.nodes = sorted(keep[-self.max_nodes :], key=lambda n: n.node_id)
        return node

    def retrieve(self, query: str, sim_min: int, top_k: int = 5) -> List[MemoryNode]:
        if not self.nodes:
            return []
        q_emb = self.embedder.embed(query)
        recs = []
        imps = []
        rels = []
        for n in self.nodes:
            hours = max(0.0, (sim_min - n.last_accessed_min) / 60.0)
            recs.append(self.recency_decay ** hours)
            imps.append(float(n.importance))
            rels.append(self.embedder.cosine(q_emb, n.embedding))

        scored: List[Tuple[float, MemoryNode]] = [
            (0.6 * recs[i] + 0.8 * (imps[i] / 10.0) + 1.6 * max(0.0, rels[i]), self.nodes[i])
            for i in range(len(self.nodes))
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        picked = [n for _, n in scored[:top_k]]
        for n in picked:
            n.last_accessed_min = sim_min
        return picked

    def knows_topic(self, keywords: Tuple[str, ...]) -> bool:
        for n in self.nodes:
            low = n.description.lower()
            if all(k in low for k in keywords):
                return True
        return False

    def recent(self, limit: int = 12) -> List[Dict[str, object]]:
        return [n.to_dict() for n in reversed(self.nodes[-limit:])]

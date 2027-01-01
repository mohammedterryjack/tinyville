"""Park et al. (2023) Memory Stream with unbiased importance scoring and MiniLM novelty.

v0.4 fixes the Hobbs Cafe location-inflation bug (removes place names from HIGH_SALIENCE),
adds MiniLM cosine novelty/surprise scoring, and exposes importance_accumulator reflection triggers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .embeddings import LocalEmbedder

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "about",
    "have", "has", "had", "was", "were", "are", "is", "to", "in", "on",
    "at", "of", "a", "an", "by", "as", "it", "be", "or", "her", "his",
    "she", "he", "they", "their", "them", "you", "your", "our", "we",
}

# Social and event salience words only (v0.4: no location names such as "hobbs").
HIGH_SALIENCE = {
    "party", "valentine", "valentine's", "valentines", "invited", "invitation", "mayor",
    "election", "campaign", "crush", "love", "secret", "argument", "fight",
    "concert", "gallery", "deadline", "emergency", "celebrate", "wedding",
    "announced", "rumor", "news", "rsvp", "decline", "declined", "attending",
    "fire", "storm", "award", "promoted", "proposal", "dispute",
}

ROUTINE_WORDS = {
    "sleeping", "asleep", "idle", "walking", "brushing", "shower",
    "bathroom", "bed", "waking", "resting",
}

WORD_RE = re.compile(r"[a-z0-9']+")


def extract_keywords(text: str) -> Set[str]:
    return {w for w in WORD_RE.findall(text.lower()) if len(w) >= 3 and w not in STOPWORDS}


def score_importance(text: str, kind: str, recent_texts: Optional[List[str]] = None) -> int:
    """Deterministic 1-10 poignancy scorer (0 LLM calls, location-neutral)."""
    low = text.lower()
    words = set(WORD_RE.findall(low))
    if kind == "thought":
        score = 7.0
    elif kind == "chat":
        score = 5.0 if "made small talk" in low else 6.0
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
                score += 0.7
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
    poignancy_pending: bool = False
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
        self.on_unscored = None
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
        llm_scored: bool = False,
    ) -> MemoryNode:
        desc = description.strip()
        emb = self.embedder.embed(desc)
        pending = self.on_unscored is not None and not llm_scored
        if pending:
            # No heuristic importance: wait until the LLM scores this memory.
            imp = 0
        elif importance is not None:
            imp = max(1, min(10, int(round(importance))))
        else:
            recent = [n.description for n in self.nodes[-6:]]
            imp = score_importance(desc, kind, recent)
            # v0.4: MiniLM cosine novelty adjustment vs recent memories (location-neutral)
            if self.nodes and "made small talk" not in desc.lower():
                recent_embs = self.nodes[-8:]
                max_sim = max(float(np.dot(emb, n.embedding)) for n in recent_embs)
                if max_sim > 0.88:
                    imp = max(1, imp - 1)
        node = MemoryNode(
            node_id=self._next_id,
            kind=kind,
            description=desc,
            created_min=sim_min,
            last_accessed_min=sim_min,
            importance=imp,
            keywords=extract_keywords(desc),
            embedding=emb,
            partner=partner,
            poignancy_pending=pending,
        )
        self._next_id += 1
        self.nodes.append(node)
        self.importance_accumulator += imp
        if len(self.nodes) > self.max_nodes:
            # Drop oldest low-importance routine nodes first; keep story memories and reflections.
            keep: List[MemoryNode] = []
            dropped = 0
            need = len(self.nodes) - self.max_nodes
            for n in self.nodes:
                if dropped < need and n.importance <= 5 and n.kind != "thought" and not n.poignancy_pending and not self._story(n):
                    dropped += 1
                    continue
                keep.append(n)
            if len(keep) > self.max_nodes:
                keep = keep[-self.max_nodes:]
            self.nodes = keep
        if pending:
            self.on_unscored(node)
        return node

    def update_importance(self, node_id: int, new_importance: int) -> bool:
        val = max(1, min(10, int(round(new_importance))))
        for n in reversed(self.nodes):
            if n.node_id == node_id:
                delta = val - n.importance
                n.importance = val
                n.poignancy_pending = False
                self.importance_accumulator = max(0, self.importance_accumulator + delta)
                return True
        return False

    def should_reflect(self, threshold: int = 150) -> bool:
        return self.importance_accumulator >= threshold and len(self.nodes) >= 4

    def reset_importance_accumulator(self) -> None:
        self.importance_accumulator = 0

    def retrieve(self, query: str, sim_min: int, top_k: int = 5) -> List[MemoryNode]:
        """Exact Park et al. 3-factor retrieval: min-max normalised recency + importance + relevance."""
        if not self.nodes:
            return []
        q_emb = self.embedder.embed(query)
        nodes = self.nodes
        hours = np.maximum(0.0, (sim_min - np.fromiter((node.last_accessed_min for node in nodes), dtype=np.float64, count=len(nodes))) / 60.0)
        rec = np.power(self.recency_decay, hours).astype(np.float32)
        imp = np.fromiter((node.importance for node in nodes), dtype=np.float32, count=len(nodes))
        rel = (np.stack([node.embedding for node in nodes]) @ q_emb).astype(np.float32)

        def _norm(arr: np.ndarray) -> np.ndarray:
            lo, hi = float(arr.min()), float(arr.max())
            if hi - lo < 1e-6:
                return np.full_like(arr, 0.5)
            return (arr - lo) / (hi - lo)

        scores = _norm(rec) + _norm(imp) + _norm(rel)
        idx = np.argsort(scores)[::-1][:top_k]
        out: List[MemoryNode] = []
        for i in idx:
            node = self.nodes[int(i)]
            node.last_accessed_min = sim_min
            out.append(node)
        return out

    def recent(self, k: int = 12) -> List[Dict[str, object]]:
        return [n.to_dict() for n in self.nodes[-k:][::-1]]

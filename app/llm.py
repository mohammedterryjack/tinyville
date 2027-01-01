"""Async client for local llama.cpp OpenAI-compatible server.

v0.4 adds Oakwood-style grammar-constrained structured outputs (dynamic strict JSON
schemas with enumerated valid sectors/arenas, plus compact whitespace-free GBNF
grammars) so choice-type roles (destination choice, decide_to_talk, daily plan
revisions, RSVP/replan, batched poignancy) run fast and reliably on Qwen3-1.7B.

Design rules:
  * The simulation loop never blocks on LLM calls (except explicit user interviews).
  * Shared system prompt prefix + cache_prompt=True for llama.cpp KV-cache reuse.
  * Robust JSON parsing that strips <think> blocks and markdown fences.
"""
from __future__ import annotations

import heapq
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
FENCE_RE = re.compile(r"```(?:json)?s*(.*?)s*```", re.DOTALL | re.IGNORECASE)

# Shared prefix for llama.cpp prompt-cache reuse across every background call.
SYSTEM_PREFIX = "You are the narrator of Smallville, a small town. Write in English only. Reply with one compact JSON object only."

# Legacy/static schemas kept for backward compatibility and fallback.
INTENT_SCHEMA = {
    "type": "object",
    "properties": {
        "intents": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 6,
        }
    },
    "required": ["intents"],
    "additionalProperties": False,
}

CONVERSATION_SCHEMA = {
    "type": "object",
    "properties": {
        "turns": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 2,
            "maxItems": 2,
        },
        "summary": {"type": "string"},
        "mentions_party": {"type": "boolean"},
        "mentions_mayor": {"type": "boolean"},
        "rsvp": {"type": "string", "enum": ["none", "attend", "decline", "maybe"]},
        "replan_sector": {"type": "string"},
        "rel_delta": {"type": "string", "enum": ["warmer", "neutral", "cooler"]},
        "rel_note": {"type": "string"},
        "poignancy": {"type": "integer", "minimum": 1, "maximum": 10},
    },
    "required": [
        "turns", "summary", "mentions_party", "mentions_mayor",
        "rsvp", "replan_sector", "rel_delta", "rel_note", "poignancy",
    ],
    "additionalProperties": False,
}

DECIDE_TO_TALK_SCHEMA = {
    "type": "object",
    "properties": {
        "talk": {"type": "boolean"},
        "topic": {"type": "string", "enum": ["none", "party", "mayor", "memory", "smalltalk"]},
    },
    "required": ["talk", "topic"],
    "additionalProperties": False,
}

REFLECTION_SCHEMA = {
    "type": "object",
    "properties": {"insight": {"type": "string"}},
    "required": ["insight"],
    "additionalProperties": False,
}

INTERVIEW_SCHEMA = {
    "type": "object",
    "properties": {"reply": {"type": "string"}},
    "required": ["reply"],
    "additionalProperties": False,
}

DAILY_PLAN_SCHEMA = INTENT_SCHEMA


def conversation_schema(valid_sectors: Sequence[str]) -> Dict[str, Any]:
    """Dynamic strict JSON schema: dialogue first, news/RSVP flags last (neutral order)."""
    sector_enum = ["stay"] + list(dict.fromkeys(valid_sectors))
    return {
        "type": "object",
        "properties": {
            "turns": {
                "type": "array",
                "items": {"type": "string", "maxLength": 220},
                "minItems": 2,
                "maxItems": 2,
            },
            "summary": {"type": "string", "maxLength": 240},
            "planning_thought": {"type": "string", "maxLength": 220},
            "replan_sector": {"type": "string", "enum": sector_enum},
            "rel_delta": {"type": "string", "enum": ["warmer", "neutral", "cooler"]},
            "rel_note": {"type": "string", "maxLength": 60},
            "poignancy": {"type": "integer", "minimum": 1, "maximum": 10},
            "mentions_party": {"type": "boolean"},
            "mentions_mayor": {"type": "boolean"},
            "rsvp": {"type": "string", "enum": ["none", "attend", "decline", "maybe"]},
        },
        "required": [
            "turns", "summary", "replan_sector", "rel_delta", "rel_note", "poignancy",
            "mentions_party", "mentions_mayor", "rsvp",
        ],
        "additionalProperties": False,
    }


def utterance_schema(final: bool, valid_sectors: Sequence[str]) -> Dict[str, Any]:
    """One iterative conversation turn (Stanford iterative_convo). The closing turn
    also carries the conversation summary and social effects."""
    props: Dict[str, Any] = {
        "utterance": {"type": "string", "maxLength": 220},
        "end": {"type": "boolean"},
    }
    required = ["utterance", "end"]
    if final:
        base = conversation_schema(valid_sectors)
        props["planning_thought"] = {"type": "string", "maxLength": 220}
        required.append("planning_thought")
        for key in ("summary", "replan_sector", "rel_delta", "rel_note", "poignancy",
                    "mentions_party", "mentions_mayor"):
            props[key] = base["properties"][key]
            required.append(key)
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


def rsvp_batch_schema(agents: Sequence[str], allow_maybe: bool = True) -> Dict[str, Any]:
    """Dynamic strict JSON schema for batched neutral party RSVP decisions."""
    uniq = list(dict.fromkeys(agents))
    n = max(1, len(uniq))
    opts = ["attend", "decline", "maybe"] if allow_maybe else ["attend", "decline"]
    return {
        "type": "object",
        "properties": {
            "decisions": {
                "type": "array",
                "minItems": n,
                "maxItems": n,
                "items": {
                    "type": "object",
                    "properties": {
                        "agent": {"type": "string", "enum": uniq},
                        "reason": {"type": "string", "maxLength": 55},
                        "rsvp": {"type": "string", "enum": opts},
                    },
                    "required": ["agent", "reason", "rsvp"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["decisions"],
        "additionalProperties": False,
    }


def decide_to_talk_grammar() -> str:
    """Whitespace-free GBNF grammar for decide_to_talk (~14-16 output tokens, Oakwood pattern)."""
    # GBNF string literals need escaped double quotes.
    start = json.dumps('{"talk":')
    middle = json.dumps(',"topic":"')
    end = json.dumps('"}')
    return (
        f"root ::= {start} bool {middle} topic {end}\n"
        'bool ::= "true" | "false"\n'
        'topic ::= "none" | "party" | "mayor" | "memory" | "smalltalk"\n'
    )


def destination_batch_schema(
    agents: Sequence[str],
    valid_sectors: Sequence[str],
    valid_arenas: Sequence[str],
) -> Dict[str, Any]:
    """Dynamic strict JSON schema for batched multi-agent destination choice."""
    n = max(1, len(agents))
    sector_enum = list(dict.fromkeys(valid_sectors)) or ["@home", "Hobbs Cafe"]
    arena_enum = list(dict.fromkeys(valid_arenas)) or ["any"]
    return {
        "type": "object",
        "properties": {
            "choices": {
                "type": "array",
                "minItems": n,
                "maxItems": n,
                "items": {
                    "type": "object",
                    "properties": {
                        "agent": {"type": "string", "enum": list(agents)},
                        "sector": {"type": "string", "enum": sector_enum},
                        "arena": {"type": "string", "enum": arena_enum},
                        "activity": {"type": "string", "maxLength": 110},
                    },
                    "required": ["agent", "sector", "arena", "activity"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["choices"],
        "additionalProperties": False,
    }


PLAN_HOURS = [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
PLAN_BLOCK_LIMIT = 110


def plan_block_schema(valid_sectors: Sequence[str]) -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "hour": {"type": "integer", "enum": list(PLAN_HOURS)},
            "sector": {"type": "string", "enum": list(dict.fromkeys(valid_sectors))},
            "activity": {"type": "string", "minLength": 3, "maxLength": PLAN_BLOCK_LIMIT},
        },
        "required": ["hour", "sector", "activity"],
        "additionalProperties": False,
    }


def daily_plan_batch_schema(n: int, valid_sectors: Sequence[str]) -> Dict[str, Any]:
    """Structured daily plan (Stanford daily_planning_v6 + hourly schedule), as plan blocks.

    Each resident gets a broad-strokes plan for the day: a few blocks with the hour,
    the place and the activity. Hours the model does not give keep the routine.
    """
    k = max(1, min(6, n))
    return {
        "type": "object",
        "properties": {
            "plans": {
                "type": "array",
                "minItems": k,
                "maxItems": k,
                "items": {
                    "type": "object",
                    "properties": {
                        "wake_hour": {"type": "integer", "enum": [6, 7, 8, 9]},
                        "intent": {"type": "string", "minLength": 8, "maxLength": 120},
                        "blocks": {
                            "type": "array",
                            "minItems": 3,
                            "maxItems": 6,
                            "items": plan_block_schema(valid_sectors),
                        },
                    },
                    "required": ["wake_hour", "intent", "blocks"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["plans"],
        "additionalProperties": False,
    }


def replan_schema(valid_sectors: Sequence[str]) -> Dict[str, Any]:
    """Revised plan for the rest of the day after a conversation (Stanford new_decomp_schedule)."""
    return {
        "type": "object",
        "properties": {
            "blocks": {
                "type": "array",
                "minItems": 1,
                "maxItems": 5,
                "items": plan_block_schema(valid_sectors),
            }
        },
        "required": ["blocks"],
        "additionalProperties": False,
    }


def poignancy_batch_schema(ids: Sequence[int]) -> Dict[str, Any]:
    """Dynamic strict JSON schema for batched non-routine memory poignancy scoring."""
    uniq = list(dict.fromkeys(int(x) for x in ids))
    n = max(1, len(uniq))
    return {
        "type": "object",
        "properties": {
            "scores": {
                "type": "array",
                "minItems": n,
                "maxItems": n,
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer", "enum": uniq},
                        "score": {"type": "integer", "enum": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]},
                    },
                    "required": ["id", "score"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["scores"],
        "additionalProperties": False,
    }


def compact_json_grammar(schema: Dict[str, Any]) -> str:
    """Convert the simulation's JSON schemas to GBNF without insignificant whitespace."""
    rules: Dict[str, str] = {}

    def lit(text: str) -> str:
        return json.dumps(text, ensure_ascii=False)

    def build(s: Dict[str, Any]) -> str:
        if "enum" in s:
            expr = " | ".join(lit(json.dumps(v, ensure_ascii=False, separators=(",", ":"))) for v in s["enum"])
        else:
            typ = s.get("type")
            if typ == "object":
                parts: List[str] = []
                for i, (key, value) in enumerate(s.get("properties", {}).items()):
                    prefix = ("{" if i == 0 else ",") + json.dumps(key, ensure_ascii=False) + ":"
                    parts.extend([lit(prefix), build(value)])
                if not parts:
                    parts = [lit("{")]
                parts.append(lit("}"))
                expr = " ".join(parts)
            elif typ == "array":
                item = build(s["items"])
                lo = s.get("minItems", 0)
                hi = s.get("maxItems", max(lo, 6))
                if hi == 0:
                    expr = lit("[]")
                elif lo == hi:
                    seq = [item]
                    for _ in range(1, hi):
                        seq.extend([lit(","), item])
                    expr = " ".join([lit("[")] + seq + [lit("]")])
                else:
                    closing = lit("]")
                    # Choose whether to close or add another item.
                    end_name = "r%d" % (len(rules) + 1)
                    rules[end_name] = closing
                    states = {hi: end_name}
                    for k in range(hi - 1, -1, -1):
                        name = "r%d" % (len(rules) + 1)
                        rules[name] = ""
                        add = ("" if k == 0 else lit(",") + " ") + item + " " + states[k + 1]
                        rules[name] = (closing + " | " + add) if k >= lo else add
                        states[k] = name
                    expr = lit("[") + " " + states[0]
            elif typ == "string":
                limit = min(int(s.get("maxLength", 120)), 240)
                minimum = int(s.get("minLength", 0))
                expr = lit('"') + " json-char{%d,%d} " % (minimum, limit) + lit('"')
            elif typ == "boolean":
                expr = lit("true") + " | " + lit("false")
            elif typ == "integer":
                lo, hi = int(s.get("minimum", 0)), int(s.get("maximum", 23))
                expr = " | ".join(lit(str(v)) for v in range(lo, hi + 1))
            else:
                raise ValueError("Unsupported schema type: %r" % (typ,))
        for name, existing in rules.items():
            if existing == expr:
                return name
        name = "r%d" % (len(rules) + 1)
        rules[name] = expr
        return name

    root = build(schema)
    lines = ["root ::= " + root]
    lines.extend(f"{name} ::= {expr}" for name, expr in rules.items())
    if any("json-char" in expr for expr in rules.values()):
        lines.append(r'''json-char ::= [\x20-\x21\x23-\x5B\x5D-\x7E] | "\\" ["\\/bfnrt]''')
    return "\n".join(lines) + "\n"


try:  # Installed in the Jetson image (json-repair==0.64.11); optional elsewhere.
    import json_repair  # type: ignore
except Exception:  # pragma: no cover
    json_repair = None

PARSE_STATS = {"strict": 0, "salvage": 0, "repair": 0, "fail": 0}

_PAIR_RE = re.compile(
    r'"((?:\\.|[^"\\])*)"\s*:\s*(\[[^\[\]]*\]|\{[^{}]*\}|"(?:\\.|[^"\\])*"|-?\d+(?:\.\d+)?|true|false|null)',
    re.S,
)


def _raw_ends_in_string(raw: str) -> bool:
    in_string = False
    escape = False
    for ch in raw or "":
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
    return in_string


def _salvage_pairs(body: str) -> Dict[str, Any]:
    """Pull complete "key": value pairs out of broken or truncated JSON text (Oakwood approach)."""
    found: Dict[str, Any] = {}
    for m in _PAIR_RE.finditer(body):
        try:
            found[m.group(1)] = json.loads(m.group(2))
        except Exception:
            continue
    # turns: keep every finished string even if the array was cut off.
    m = re.search(r'"turns"\s*:\s*\[(.*)', body, re.S)
    if m and "turns" not in found:
        items = re.findall(r'"((?:\\.|[^"\\])*)"\s*(?:,|\]|$)', m.group(1))
        if items:
            found["turns"] = [json.loads('"' + x + '"') for x in items]
    return found


def _drop_unfinished_tail(raw: str, obj: Dict[str, Any]) -> Dict[str, Any]:
    """After repair, drop a trailing turn only when the cut happened inside the turns array."""
    if not _raw_ends_in_string(raw):
        return obj
    turns = obj.get("turns")
    if isinstance(turns, list) and turns:
        m = re.search(r'"turns"\s*:\s*\[', raw)
        if m and "]" not in raw[m.end():]:
            obj = dict(obj)
            obj["turns"] = turns[:-1]
    return obj


def _close_truncated(body: str) -> Optional[Dict[str, Any]]:
    """Repair a JSON object cut off at the end by closing open strings and brackets.

    Only the tail is completed; nothing is invented beyond closing delimiters. A
    dangling comma or colon at the cut is removed first.
    """
    stack: List[str] = []
    in_string = False
    escape = False
    for ch in body:
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if stack:
                stack.pop()
    candidate = body
    if in_string:
        candidate += '"'
    candidate = candidate.rstrip()
    while candidate and candidate[-1] in ",:":
        candidate = candidate[:-1].rstrip()
    candidate += "".join(reversed(stack))
    try:
        obj = json.loads(candidate)
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def parse_json_robust(raw: str) -> Optional[Dict[str, Any]]:
    """Strict parse, then salvage of complete fields, then json_repair (Oakwood beacon-game method)."""
    if not raw:
        return None
    text = THINK_RE.sub("", raw).strip()
    m = FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            PARSE_STATS["strict"] += 1
            return obj
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                PARSE_STATS["strict"] += 1
                return obj
        except Exception:
            pass
    if start == -1:
        PARSE_STATS["fail"] += 1
        return None
    body = text[start:]
    # Close a reply that was cut off (unterminated string / missing brackets) and retry strictly.
    closed = _close_truncated(body)
    if closed is not None:
        PARSE_STATS["salvage"] += 1
        return _drop_unfinished_tail(body, closed)
    if json_repair is not None:
        try:
            repaired = json_repair.loads(body)
        except Exception:
            repaired = None
        if isinstance(repaired, dict) and repaired:
            PARSE_STATS["repair"] += 1
            return _drop_unfinished_tail(body, repaired)
    salvaged = _salvage_pairs(body)
    if salvaged and "intent" not in salvaged and "agent" not in salvaged and "score" not in salvaged:
        PARSE_STATS["salvage"] += 1
        return salvaged
    PARSE_STATS["fail"] += 1
    return None


# Total attempts, including JSON repair, from Stanford's safe_generate_response calls.
STANFORD_ATTEMPTS = {
    "conversation": 5,       # create_conversation
    "decide_to_talk": 5,     # decide_to_talk
    "destination": 5,        # action_sector / action_arena
    "poignancy": 3,          # event/chat/thought poignancy
    "rsvp": 5,               # decide_to_react / new_decomp_schedule
    "reflection": 5,         # insight_and_guidance
    "daily_intent": 5,       # daily_plan
    "replan": 5,             # new_decomp_schedule
    "interview": 3,          # agent_chat
}


def strict_json(raw: str) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    text = THINK_RE.sub("", raw).strip()
    m = FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def valid_structured(value: Any, schema: Dict[str, Any]) -> bool:
    """Validate a model response against the role's structured-output schema."""
    typ = schema.get("type")
    if typ == "object":
        if not isinstance(value, dict):
            return False
        if any(k not in value for k in schema.get("required", [])):
            return False
        return all(valid_structured(value[k], sub) for k, sub in schema.get("properties", {}).items() if k in value)
    if typ == "array":
        if not isinstance(value, list):
            return False
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", 10**9):
            return False
        return all(valid_structured(v, schema.get("items", {})) for v in value)
    if typ == "string" and not isinstance(value, str):
        return False
    if typ == "boolean" and not isinstance(value, bool):
        return False
    if typ == "integer" and (not isinstance(value, int) or isinstance(value, bool)):
        return False
    if typ == "number" and (not isinstance(value, (int, float)) or isinstance(value, bool)):
        return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    if typ in ("integer", "number"):
        if value < schema.get("minimum", float("-inf")) or value > schema.get("maximum", float("inf")):
            return False
    return True


def valid_role_result(job_type: str, res: Any, schema: Dict[str, Any]) -> bool:
    if not valid_structured(res, schema) or not isinstance(res, dict):
        return False
    def nonempty(v):
        return isinstance(v, str) and bool(v.strip())
    if job_type == "conversation" and "utterance" in res:
        if not nonempty(res["utterance"]) or not any(c.isalnum() for c in res["utterance"]):
            return False
        if "summary" in res and not nonempty(res["summary"]):
            return False
    elif job_type == "conversation":
        if not all(nonempty(t) and any(c.isalnum() for c in t) for t in res["turns"]) or not nonempty(res["summary"]):
            return False
    elif job_type == "reflection":
        return nonempty(res.get("insight"))
    elif job_type == "interview":
        return nonempty(res.get("reply"))
    elif job_type == "daily_intent":
        for plan in res.get("plans", []):
            if not nonempty(plan.get("intent")) or plan["intent"].strip() in ("wake_hour", "intent", "party_rsvp", "override_hour", "override_sector", "override_activity"):
                return False
    for group, key in (("choices", "agent"), ("decisions", "agent"), ("scores", "id")):
        if group in res and schema.get("properties", {}).get(group):
            ids = [x.get(key) for x in res[group]]
            enum = schema["properties"][group]["items"]["properties"][key].get("enum", [])
            if len(set(ids)) != len(ids) or set(ids) != set(enum):
                return False
    return True


@dataclass(order=True)
class _LLMJob:
    priority: int
    seq: int
    job_key: str = field(compare=False)
    job_type: str = field(compare=False)
    system_prompt: str = field(compare=False)
    user_prompt: str = field(compare=False)
    schema_name: str = field(compare=False)
    schema: Dict[str, Any] = field(compare=False)
    max_tokens: int = field(compare=False)
    callback: Callable[[Optional[Dict[str, Any]]], None] = field(compare=False)
    stale: Optional[Callable[[], bool]] = field(compare=False, default=None)
    on_drop: Optional[Callable[[str], None]] = field(compare=False, default=None)
    enqueued_at: float = field(compare=False, default=0.0)
    grammar: Optional[str] = field(compare=False, default=None)
    # Extra semantic check (English only, no fragments). A failure counts as invalid output.
    validator: Optional[Callable[[Dict[str, Any]], bool]] = field(compare=False, default=None)


class _Bucket:
    """Token bucket measured in real seconds."""

    def __init__(self, per_min: float, burst: float):
        self.rate = max(0.0, per_min) / 60.0
        self.burst = max(1.0, burst)
        self.tokens = self.burst
        self.t = time.monotonic()

    def allow(self) -> bool:
        if self.rate <= 0:
            return True
        now = time.monotonic()
        self.tokens = min(self.burst, self.tokens + (now - self.t) * self.rate)
        self.t = now
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False


class LocalLLMClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        workers: Optional[int] = None,
        enabled: bool = True,
    ):
        self.base_url = (base_url or os.environ.get("LLAMA_URL", "http://127.0.0.1:8092")).rstrip("/")
        self.model_name = model_name or os.environ.get("LLM_MODEL_NAME", "Qwen3-1.7B-Q4_K_M")
        self.workers = workers or int(os.environ.get("LLM_WORKERS", os.environ.get("LLAMA_PARALLEL", "2")))
        self.enabled = enabled and os.environ.get("LLM_DISABLED", "0") != "1"
        self.timeout_s = float(os.environ.get("LLM_TIMEOUT_S", "45"))
        self.queue_max = None  # Backpressure slows the simulation clock instead of dropping work.
        # v0.5.1: depth split into jobs not yet started and jobs a worker is running.
        self._lock = threading.Lock()
        self._pq: List[_LLMJob] = []
        self._pending_keys: set = set()
        self._seq = 0
        self._cond = threading.Condition(self._lock)
        self._stop = False
        self._threads: List[threading.Thread] = []
        self._running = 0
        self._interviews_active = 0
        # Recent service time per background call (EWMA), used by the adaptive budget.
        self.latency_ewma_s = 0.0
        self.latency_samples = 0

        # Telemetry
        self.healthy = False
        self.last_health_check = 0.0
        self.total_calls = 0
        self.valid_json_calls = 0
        self.failed_calls = 0
        self.total_latency_s = 0.0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.cached_prompt_tokens = 0
        self.calls_by_type: Dict[str, int] = {
            "daily_intent": 0,
            "conversation": 0,
            "decide_to_talk": 0,
            "destination": 0,
            "poignancy": 0,
            "rsvp": 0,
            "reflection": 0,
            "interview": 0,
        }
        self.latency_by_type: Dict[str, float] = {}
        self.completion_tokens_by_type: Dict[str, int] = {}
        self.dropped: Dict[str, int] = {"stale": 0, "queue_full": 0, "type_cap": 0, "rate_limit": 0, "duplicate": 0}
        self.max_queue_depth = 0
        self.interview_lock = threading.Semaphore(1)
        self._outstanding = 0
        self._local = threading.local()
        self.retries = 0
        self.repair_attempts = 0
        self.fail_safes: Dict[str, int] = {k: 0 for k in STANFORD_ATTEMPTS}

        if self.enabled:
            self.check_health(force=True)
            for i in range(max(1, self.workers)):
                t = threading.Thread(target=self._worker_loop, name=f"llm-worker-{i}", daemon=True)
                t.start()
                self._threads.append(t)

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        for t in self._threads:
            t.join(timeout=2.0)

    def check_health(self, force: bool = False) -> bool:
        if not self.enabled:
            self.healthy = False
            return False
        now = time.time()
        if not force and (now - self.last_health_check) < 4.0:
            return self.healthy
        self.last_health_check = now
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=2.0) as resp:
                self.healthy = resp.status == 200
        except Exception:
            self.healthy = False
        return self.healthy

    def queue_depth(self) -> int:
        with self._lock:
            return len(self._pq)

    def queued_of_type(self, job_type: str) -> int:
        with self._lock:
            return sum(1 for j in self._pq if j.job_type == job_type)

    def _drop_locked(self, job: _LLMJob, reason: str) -> None:
        self._pending_keys.discard(job.job_key)
        self.dropped[reason] = self.dropped.get(reason, 0) + 1

    def conversation_load(self) -> Tuple[int, int]:
        """(jobs queued + running + interviews waiting/running, parallel slots)."""
        with self._lock:
            return len(self._pq) + self._running + self._interviews_active, max(1, self.workers)

    def latency_estimate(self) -> float:
        """Recent seconds per background call; 0.0 until the first call finished."""
        with self._lock:
            return self.latency_ewma_s

    def _note_latency(self, dt: float, job_type: str = "") -> None:
        with self._lock:
            if job_type == "conversation":
                if not getattr(self, "_conv_latency_seen", False):
                    self.latency_samples = 0
                    self._conv_latency_seen = True
            elif getattr(self, "_conv_latency_seen", False):
                return
            if self.latency_samples == 0:
                self.latency_ewma_s = dt
            else:
                self.latency_ewma_s = 0.7 * self.latency_ewma_s + 0.3 * dt
            self.latency_samples += 1

    def sweep_stale(self) -> int:
        """Drop queued jobs whose stale() predicate is true. Cheap; called from the sim tick."""
        dropped: List[_LLMJob] = []
        with self._lock:
            if not self._pq:
                return 0
            keep: List[_LLMJob] = []
            for j in self._pq:
                if j.stale is not None:
                    try:
                        is_stale = j.stale()
                    except Exception:
                        is_stale = False
                else:
                    is_stale = False
                if is_stale:
                    dropped.append(j)
                    self._drop_locked(j, "stale")
                    self._outstanding -= 1
                else:
                    keep.append(j)
            if dropped:
                heapq.heapify(keep)
                self._pq = keep
        for j in dropped:
            if j.on_drop:
                try:
                    j.on_drop("stale")
                except Exception:
                    pass
        return len(dropped)

    def enqueue(
        self,
        priority: int,
        job_key: str,
        job_type: str,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        schema: Dict[str, Any],
        max_tokens: int,
        callback: Callable[[Optional[Dict[str, Any]]], None],
        stale: Optional[Callable[[], bool]] = None,
        on_drop: Optional[Callable[[str], None]] = None,
        grammar: Optional[str] = None,
        validator: Optional[Callable[[Dict[str, Any]], bool]] = None,
    ) -> bool:
        """Queue every request. Load never rejects, evicts or replaces a job."""
        if not self.enabled or self._stop:
            return False
        with self._cond:
            if job_key in self._pending_keys:
                # Keep distinct requests even if a caller reuses a key.
                job_key = f"{job_key}:{self._seq + 1}"
            self._seq += 1
            self._pending_keys.add(job_key)
            job = _LLMJob(
                priority=priority,
                seq=self._seq,
                job_key=job_key,
                job_type=job_type,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                schema_name=schema_name,
                schema=schema,
                max_tokens=max_tokens,
                callback=callback,
                stale=stale,
                on_drop=on_drop,
                enqueued_at=time.monotonic(),
                grammar=grammar,
                validator=validator,
            )
            self._outstanding += 1
            heapq.heappush(self._pq, job)
            self.max_queue_depth = max(self.max_queue_depth, len(self._pq))
            self._cond.notify()
        return True

    def outstanding(self) -> int:
        """Queued and running jobs, including callbacks that have not finished."""
        with self._lock:
            return self._outstanding

    def cancel_queued(self) -> None:
        """Cancel work only when the user resets the town."""
        with self._cond:
            self._outstanding -= len(self._pq)
            self._pq.clear()
            self._pending_keys.clear()

    def call_sync(
        self,
        job_type: str,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        schema: Dict[str, Any],
        max_tokens: int = 120,
        temperature: float = 0.7,
        grammar: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        args = (job_type, system_prompt, user_prompt, schema_name, schema, max_tokens, temperature, grammar)
        if job_type != "interview":
            return self._call_sync(*args)
        with self._cond:
            self._interviews_active += 1
        try:
            return self._call_sync(*args)
        finally:
            with self._cond:
                self._interviews_active -= 1
                self._cond.notify_all()

    def _call_sync(
        self,
        job_type: str,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        schema: Dict[str, Any],
        max_tokens: int = 120,
        temperature: float = 0.7,
        grammar: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        deferred = getattr(self._local, "deferred", False)
        if deferred:
            self._local.raw = ""
            self._local.unavailable = False
        elif not self.check_health():
            return None
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if not grammar and job_type in ("conversation", "daily_intent", "replan", "destination", "poignancy", "rsvp") and schema.get("properties"):
            grammar = compact_json_grammar(schema)
        if grammar:
            # Custom GBNF only (Oakwood pattern: avoid optional-whitespace schema bloat).
            payload["grammar"] = grammar
        else:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            if deferred:
                # A missing server is not an invalid model output. Keep waiting for it.
                reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
                if isinstance(reason, TimeoutError):
                    # Time pressure is not invalid output. The resident keeps waiting.
                    self._local.unavailable = True
                elif isinstance(exc, urllib.error.HTTPError) and exc.code in (502, 503, 504):
                    self._local.unavailable = True
                elif isinstance(exc, urllib.error.URLError) and not isinstance(exc, urllib.error.HTTPError):
                    self._local.unavailable = not self.check_health(force=True)
                elif isinstance(exc, (ConnectionError, OSError)) and not isinstance(exc, urllib.error.HTTPError):
                    self._local.unavailable = not self.check_health(force=True)
            dt = time.perf_counter() - t0
            with self._lock:
                self.total_calls += 1
                self.failed_calls += 1
                self.total_latency_s += dt
                self.calls_by_type[job_type] = self.calls_by_type.get(job_type, 0) + 1
                self.latency_by_type[job_type] = self.latency_by_type.get(job_type, 0.0) + dt
            return None

        dt = time.perf_counter() - t0
        usage = body.get("usage") or {}
        prompt_tok = int(usage.get("prompt_tokens", 0) or 0)
        comp_tok = int(usage.get("completion_tokens", 0) or 0)
        cached_tok = int(
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            or (body.get("timings") or {}).get("cache_n", 0)
            or 0
        )
        content = ""
        choices = body.get("choices") or []
        if choices:
            content = ((choices[0].get("message") or {}).get("content")) or ""
        if deferred:
            self._local.raw = content
            parsed = strict_json(content)
            if parsed is not None:
                PARSE_STATS["strict"] += 1
        else:
            parsed = parse_json_robust(content)
        with self._lock:
            self.total_calls += 1
            self.total_latency_s += dt
            self.total_prompt_tokens += prompt_tok
            self.total_completion_tokens += comp_tok
            self.cached_prompt_tokens += cached_tok
            self.calls_by_type[job_type] = self.calls_by_type.get(job_type, 0) + 1
            self.latency_by_type[job_type] = self.latency_by_type.get(job_type, 0.0) + dt
            self.completion_tokens_by_type[job_type] = self.completion_tokens_by_type.get(job_type, 0) + comp_tok
            if parsed is not None:
                self.valid_json_calls += 1
            else:
                self.failed_calls += 1
        return parsed

    @staticmethod
    def _acceptable(job: _LLMJob, res: Any) -> bool:
        if not valid_role_result(job.job_type, res, job.schema):
            return False
        if job.validator is not None:
            try:
                return bool(job.validator(res))
            except Exception:
                return False
        return True

    def _generate_with_retries(self, job: _LLMJob) -> Optional[Dict[str, Any]]:
        limit = STANFORD_ATTEMPTS.get(job.job_type, 5)
        attempts = 0
        prompt = job.user_prompt
        max_tokens = job.max_tokens
        while attempts < limit and not self._stop:
            if job.stale is not None:
                try:
                    if job.stale():
                        return None
                except Exception:
                    pass
            self._local.deferred = True
            self._local.raw = ""
            self._local.unavailable = False
            try:
                call_kw = {"grammar": job.grammar} if job.grammar else {}
                res = self.call_sync(
                    job.job_type, job.system_prompt, prompt, job.schema_name,
                    job.schema, max_tokens, **call_kw,
                )
            except Exception:
                res = None
            finally:
                self._local.deferred = False
            raw = self._local.raw
            if self._local.unavailable:
                # Wait for the local server; an outage must not produce invented behaviour.
                with self._cond:
                    self._cond.wait(timeout=1.0)
                continue
            attempts += 1
            if self._acceptable(job, res):
                return res
            if raw and res is None and attempts < limit:
                attempts += 1
                with self._lock:
                    self.repair_attempts += 1
                repaired = parse_json_robust(raw)
                if self._acceptable(job, repaired):
                    return repaired
            if attempts < limit:
                with self._lock:
                    self.retries += 1
                prompt = job.user_prompt + "\nReturn one complete JSON object with every required field and valid values."
                max_tokens = min(1000, max(max_tokens + 32, int(max_tokens * 1.25)))
        if self._stop:
            return None
        with self._lock:
            self.fail_safes[job.job_type] = self.fail_safes.get(job.job_type, 0) + 1
        return None

    def call_sync_with_retries(self, job_type: str, user: str, schema: Dict[str, Any], max_tokens: int,
                               validator: Optional[Callable[[Dict[str, Any]], bool]] = None) -> Optional[Dict[str, Any]]:
        job = _LLMJob(
            priority=0, seq=0, job_key="interview", job_type=job_type,
            system_prompt=SYSTEM_PREFIX, user_prompt=user, schema_name=job_type,
            schema=schema, max_tokens=max_tokens, callback=lambda res: None, validator=validator,
        )
        return self._generate_with_retries(job)

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while (not self._pq or self._interviews_active > 0) and not self._stop:
                    self._cond.wait(timeout=0.5)
                if self._stop:
                    return
                if not self._pq or self._interviews_active > 0:
                    continue
                # Oldest-first within a priority; age long-waiting work so no role starves.
                now = time.monotonic()
                old = [j for j in self._pq if now - j.enqueued_at > 60.0]
                if old:
                    job = min(old, key=lambda j: j.seq)
                    self._pq.remove(job)
                    heapq.heapify(self._pq)
                else:
                    job = heapq.heappop(self._pq)
                self._pending_keys.discard(job.job_key)
                drop = False
                if job.stale is not None:
                    try:
                        drop = bool(job.stale())
                    except Exception:
                        drop = False
                    if drop:
                        self.dropped["stale"] += 1
                if not drop:
                    self._running += 1
            try:
                if drop:
                    # Drop callbacks acquire the simulation lock, and the simulation
                    # acquires the queue lock. Call them only after releasing ours.
                    if job.on_drop:
                        job.on_drop("stale")
                    continue
                t0 = time.perf_counter()
                try:
                    res = self._generate_with_retries(job)
                except Exception:
                    res = None
                finally:
                    dt = time.perf_counter() - t0
                    with self._cond:
                        self._running -= 1
                        self._cond.notify_all()
                if res is not None:
                    self._note_latency(dt, job.job_type)
                job.callback(res)
            except Exception as exc:
                print(f"LLM callback failed ({job.job_type}): {exc!r}", flush=True)
            finally:
                with self._cond:
                    self._outstanding -= 1
                    self._cond.notify_all()

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            avg_lat = self.total_latency_s / self.total_calls if self.total_calls else 0.0
            valid_rate = self.valid_json_calls / self.total_calls if self.total_calls else 1.0
            queued_by_type: Dict[str, int] = {}
            for j in self._pq:
                queued_by_type[j.job_type] = queued_by_type.get(j.job_type, 0) + 1
            avg_by_type = {
                k: round(self.latency_by_type[k] / self.calls_by_type[k], 2)
                for k in self.calls_by_type
                if self.calls_by_type.get(k) and k in self.latency_by_type
            }
            return {
                "enabled": self.enabled,
                "healthy": self.healthy,
                "model": self.model_name,
                "url": self.base_url,
                "workers": self.workers,
                "queue_depth": len(self._pq),
                "queue_max": self.queue_max,
                "max_queue_depth": self.max_queue_depth,
                "running": self._running,
                "queued_by_type": queued_by_type,
                "total_calls": self.total_calls,
                "valid_json_calls": self.valid_json_calls,
                "failed_calls": self.failed_calls,
                "valid_json_rate": round(valid_rate, 3),
                "avg_latency_s": round(avg_lat, 2),
                "avg_latency_by_type_s": avg_by_type,
                "prompt_tokens": self.total_prompt_tokens,
                "cached_prompt_tokens": self.cached_prompt_tokens,
                "completion_tokens": self.total_completion_tokens,
                "calls_by_type": dict(self.calls_by_type),
                "dropped": dict(self.dropped),
                "dropped_total": sum(self.dropped.values()),
                "parse_stats": dict(PARSE_STATS),
                "outstanding": self._outstanding,
                "retries": self.retries,
                "repair_attempts": self.repair_attempts,
                "fail_safes": dict(self.fail_safes),
            }


def build_llm() -> LocalLLMClient:
    return LocalLLMClient()

"""Local llama.cpp client with grammar-constrained JSON and async priority queue.

Designed for Qwen3-1.7B Q4_K_M on Jetson Orin Nano 8GB (llama-server CUDA).
Disables Qwen3 thinking tokens, enables prompt prefix caching, and never blocks
the simulation loop.
"""
from __future__ import annotations

import heapq
import json
import os
import queue
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

try:
    import json_repair  # type: ignore
except Exception:
    json_repair = None


DAILY_PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "blocks": {
            "type": "array",
            "minItems": 4,
            "maxItems": 8,
            "items": {
                "type": "object",
                "properties": {
                    "hour": {"type": "integer", "minimum": 5, "maximum": 23},
                    "duration_min": {"type": "integer", "minimum": 30, "maximum": 360},
                    "sector": {"type": "string"},
                    "activity": {"type": "string"},
                    "emoji": {"type": "string"},
                },
                "required": ["hour", "duration_min", "sector", "activity", "emoji"],
            },
        }
    },
    "required": ["blocks"],
}

CONVERSATION_SCHEMA = {
    "type": "object",
    "properties": {
        "turns": {
            "type": "array",
            "minItems": 2,
            "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {
                    "speaker": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["speaker", "text"],
            },
        },
        "summary": {"type": "string"},
        "shared_event": {"type": "string"},
    },
    "required": ["turns", "summary", "shared_event"],
}

REFLECTION_SCHEMA = {
    "type": "object",
    "properties": {
        "insights": {
            "type": "array",
            "minItems": 1,
            "maxItems": 2,
            "items": {"type": "string"},
        }
    },
    "required": ["insights"],
}

INTERVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "reply": {"type": "string"},
    },
    "required": ["reply"],
}


def parse_json_robust(raw: str) -> Optional[Dict[str, Any]]:
    text = raw.strip()
    # Strip any accidental think block
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    if json_repair is not None:
        try:
            obj = json_repair.loads(text)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # Fallback: locate first { ... }
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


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
        self.workers = workers or int(os.environ.get("LLM_WORKERS", "2"))
        self.enabled = enabled and os.environ.get("LLM_DISABLED", "0") != "1"
        self.timeout_s = float(os.environ.get("LLM_TIMEOUT_S", "45"))

        self._lock = threading.Lock()
        self._pq: List[_LLMJob] = []
        self._pending_keys: set[str] = set()
        self._seq = 0
        self._cond = threading.Condition(self._lock)
        self._stop = False
        self._threads: List[threading.Thread] = []

        # Live telemetry
        self.healthy = False
        self.last_health_check = 0.0
        self.total_calls = 0
        self.valid_json_calls = 0
        self.failed_calls = 0
        self.total_latency_s = 0.0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.calls_by_type: Dict[str, int] = {"daily_plan": 0, "conversation": 0, "reflection": 0, "interview": 0}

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
    ) -> bool:
        if not self.enabled:
            return False
        with self._cond:
            if job_key in self._pending_keys or len(self._pq) >= 24:
                return False
            self._seq += 1
            self._pending_keys.add(job_key)
            heapq.heappush(
                self._pq,
                _LLMJob(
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
                ),
            )
            self._cond.notify()
            return True

    def call_sync(
        self,
        job_type: str,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        schema: Dict[str, Any],
        max_tokens: int = 320,
        temperature: float = 0.65,
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        if not self.check_health():
            return None
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "/no_think " + user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            },
        }
        t0 = time.time()
        try:
            req = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            dt = time.time() - t0
            raw = body["choices"][0]["message"]["content"]
            usage = body.get("usage") or {}
            parsed = parse_json_robust(raw)
            with self._lock:
                self.total_calls += 1
                self.calls_by_type[job_type] = self.calls_by_type.get(job_type, 0) + 1
                self.total_latency_s += dt
                self.total_prompt_tokens += int(usage.get("prompt_tokens", 0))
                self.total_completion_tokens += int(usage.get("completion_tokens", 0))
                if parsed is not None:
                    self.valid_json_calls += 1
                else:
                    self.failed_calls += 1
            return parsed
        except Exception:
            with self._lock:
                self.total_calls += 1
                self.failed_calls += 1
                self.healthy = False
            return None

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._pq and not self._stop:
                    self._cond.wait(timeout=0.5)
                if self._stop:
                    return
                job = heapq.heappop(self._pq)
            try:
                res = self.call_sync(
                    job_type=job.job_type,
                    system_prompt=job.system_prompt,
                    user_prompt=job.user_prompt,
                    schema_name=job.schema_name,
                    schema=job.schema,
                    max_tokens=job.max_tokens,
                )
                job.callback(res)
            finally:
                with self._lock:
                    self._pending_keys.discard(job.job_key)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            avg_lat = (self.total_latency_s / self.total_calls) if self.total_calls else 0.0
            valid_rate = (self.valid_json_calls / self.total_calls) if self.total_calls else 1.0
            return {
                "enabled": self.enabled,
                "healthy": self.healthy,
                "model": self.model_name,
                "url": self.base_url,
                "queue_depth": len(self._pq),
                "total_calls": self.total_calls,
                "valid_json_calls": self.valid_json_calls,
                "failed_calls": self.failed_calls,
                "valid_json_rate": round(valid_rate, 4),
                "avg_latency_s": round(avg_lat, 2),
                "prompt_tokens": self.total_prompt_tokens,
                "completion_tokens": self.total_completion_tokens,
                "calls_by_type": dict(self.calls_by_type),
            }

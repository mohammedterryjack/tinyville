"""Local llama.cpp client with grammar-constrained JSON and a bounded, priority-aware async queue.

Designed for Qwen3-1.7B Q4_K_M on Jetson Orin Nano 8GB (llama-server CUDA).
Disables Qwen3 thinking tokens, enables prompt prefix caching, and never blocks
the simulation loop.

Queue rules (v0.2 LLM budget redesign):
  * lower priority number = served first:
      0 interview (player, synchronous, never queued)
      1 daily intent (batched, several agents per call)
      2 info-spreading conversation
      3 nightly reflection (off by default)
  * bounded depth (LLM_QUEUE_MAX, default 8) and per-type caps
  * stale jobs are dropped before they run (e.g. a conversation that already ended,
    an intent for a past day) and counted
  * optional per-type token bucket so one type cannot monopolise the slots
"""
from __future__ import annotations

import heapq
import json
import os
import re
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    import json_repair  # type: ignore
except Exception:
    json_repair = None


# Stable shared system prefix: identical for every call type so llama.cpp's
# prompt cache / slot prefix reuse hits on every request.
SYSTEM_PREFIX = "You are the narrator of Smallville, a small town. Reply with one compact JSON object only."

INTENT_SCHEMA = {
    "type": "object",
    "properties": {
        "intents": {
            "type": "array",
            "minItems": 1,
            "maxItems": 6,
            "items": {"type": "string", "maxLength": 90},
        }
    },
    "required": ["intents"],
}

CONVERSATION_SCHEMA = {
    "type": "object",
    "properties": {
        "turns": {
            "type": "array",
            "minItems": 2,
            "maxItems": 2,
            "items": {"type": "string", "maxLength": 90},
        }
    },
    "required": ["turns"],
}

REFLECTION_SCHEMA = {
    "type": "object",
    "properties": {"insight": {"type": "string", "maxLength": 140}},
    "required": ["insight"],
}

INTERVIEW_SCHEMA = {
    "type": "object",
    "properties": {"reply": {"type": "string", "maxLength": 220}},
    "required": ["reply"],
}

# Kept for backwards compatibility with older imports/tests.
DAILY_PLAN_SCHEMA = INTENT_SCHEMA


def parse_json_robust(raw: str) -> Optional[Dict[str, Any]]:
    text = raw.strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = re.sub(r"^\`\`\`[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?\`\`\`$", "", text).strip()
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
    stale: Optional[Callable[[], bool]] = field(compare=False, default=None)
    on_drop: Optional[Callable[[str], None]] = field(compare=False, default=None)
    enqueued_at: float = field(compare=False, default=0.0)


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
        self.queue_max = int(os.environ.get("LLM_QUEUE_MAX", "8"))
        self.type_caps: Dict[str, int] = {
            "daily_intent": int(os.environ.get("LLM_CAP_INTENT", "5")),
            "conversation": int(os.environ.get("LLM_CAP_CONV", "4")),
            "reflection": int(os.environ.get("LLM_CAP_REFLECT", "1")),
        }
        # Per-type real-time rate limits (calls/minute). 0 disables the limit.
        self.buckets: Dict[str, _Bucket] = {
            "conversation": _Bucket(float(os.environ.get("LLM_CONV_PER_MIN", "0")), 3),
            "reflection": _Bucket(float(os.environ.get("LLM_REFLECT_PER_MIN", "0")), 1),
        }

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
            "daily_intent": 0, "conversation": 0, "reflection": 0, "interview": 0,
        }
        self.latency_by_type: Dict[str, float] = {}
        self.completion_tokens_by_type: Dict[str, int] = {}
        self.dropped: Dict[str, int] = {"stale": 0, "queue_full": 0, "type_cap": 0, "rate_limit": 0, "duplicate": 0}
        self.max_queue_depth = 0
        self.interview_lock = threading.Semaphore(1)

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
            # Daily-intent batches are much longer than conversations. Once the
            # model has written a conversation, base capacity on conversations.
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
    ) -> bool:
        if not self.enabled:
            return False
        reason = ""
        evicted: Optional[_LLMJob] = None
        with self._cond:
            if job_key in self._pending_keys:
                self.dropped["duplicate"] += 1
                return False
            cap = self.type_caps.get(job_type)
            if cap is not None and sum(1 for j in self._pq if j.job_type == job_type) >= cap:
                reason = "type_cap"
            elif len(self._pq) >= self.queue_max:
                # A higher-priority job may evict the lowest-priority queued job.
                worst = max(self._pq, key=lambda j: (j.priority, j.seq))
                if worst.priority > priority:
                    evicted = worst
                    self._pq.remove(worst)
                    heapq.heapify(self._pq)
                    self._drop_locked(worst, "queue_full")
                else:
                    reason = "queue_full"
            if not reason:
                bucket = self.buckets.get(job_type)
                if bucket is not None and not bucket.allow():
                    reason = "rate_limit"
            if reason:
                self.dropped[reason] = self.dropped.get(reason, 0) + 1
            else:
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
                        stale=stale,
                        on_drop=on_drop,
                        enqueued_at=time.monotonic(),
                    ),
                )
                self.max_queue_depth = max(self.max_queue_depth, len(self._pq))
                self._cond.notify()
        if evicted is not None and evicted.on_drop:
            try:
                evicted.on_drop("queue_full")
            except Exception:
                pass
        return not reason

    def call_sync(
        self,
        job_type: str,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        schema: Dict[str, Any],
        max_tokens: int = 120,
        temperature: float = 0.7,
    ) -> Optional[Dict[str, Any]]:
        args = (job_type, system_prompt, user_prompt, schema_name, schema, max_tokens, temperature)
        if job_type != "interview":
            return self._call_sync(*args)
        # Send interviews immediately and stop background workers from taking
        # the next free slot until the interview has finished.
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
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        if not self.check_health():
            return None
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt + " /no_think"},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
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
                self.latency_by_type[job_type] = self.latency_by_type.get(job_type, 0.0) + dt
                pt = int(usage.get("prompt_tokens", 0))
                ct = int(usage.get("completion_tokens", 0))
                self.total_prompt_tokens += pt
                self.total_completion_tokens += ct
                self.completion_tokens_by_type[job_type] = self.completion_tokens_by_type.get(job_type, 0) + ct
                self.cached_prompt_tokens += int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
                if parsed is not None:
                    self.valid_json_calls += 1
                else:
                    self.failed_calls += 1
            return parsed
        except Exception:
            with self._lock:
                self.total_calls += 1
                self.failed_calls += 1
            return None

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while (not self._pq or self._interviews_active > 0) and not self._stop:
                    self._cond.wait(timeout=0.5)
                if self._stop:
                    return
                job = heapq.heappop(self._pq)
                self._running += 1
            if job.stale is not None:
                try:
                    is_stale = job.stale()
                except Exception:
                    is_stale = False
                if is_stale:
                    with self._lock:
                        self._drop_locked(job, "stale")
                    if job.on_drop:
                        try:
                            job.on_drop("stale")
                        except Exception:
                            pass
                    with self._cond:
                        self._running -= 1
                    continue
            t_job = time.monotonic()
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
            except Exception:
                pass
            finally:
                self._note_latency(time.monotonic() - t_job, job.job_type)
                with self._lock:
                    self._pending_keys.discard(job.job_key)
                    self._running -= 1

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            avg_lat = (self.total_latency_s / self.total_calls) if self.total_calls else 0.0
            valid_rate = (self.valid_json_calls / self.total_calls) if self.total_calls else 1.0
            by_type_latency = {
                k: round(self.latency_by_type.get(k, 0.0) / v, 2) for k, v in self.calls_by_type.items() if v
            }
            queued_by_type: Dict[str, int] = {}
            for j in self._pq:
                queued_by_type[j.job_type] = queued_by_type.get(j.job_type, 0) + 1
            return {
                "enabled": self.enabled,
                "healthy": self.healthy,
                "model": self.model_name,
                "url": self.base_url,
                "workers": self.workers,
                "queue_depth": len(self._pq),
                "queue_max": self.queue_max,
                "max_queue_depth": self.max_queue_depth,
                "queued_by_type": queued_by_type,
                "total_calls": self.total_calls,
                "valid_json_calls": self.valid_json_calls,
                "failed_calls": self.failed_calls,
                "valid_json_rate": round(valid_rate, 4),
                "avg_latency_s": round(avg_lat, 2),
                "avg_latency_by_type_s": by_type_latency,
                "prompt_tokens": self.total_prompt_tokens,
                "cached_prompt_tokens": self.cached_prompt_tokens,
                "completion_tokens": self.total_completion_tokens,
                "calls_by_type": dict(self.calls_by_type),
                "dropped": dict(self.dropped),
                "dropped_total": sum(self.dropped.values()),
            }


class RoutedLLM:
    """GPU model (Qwen3-1.7B) plus an optional small CPU model (Qwen3-0.6B, -ngl 0).

    Enabled with CPU_LLM=on. Short jobs (daily_intent, reflection) go to the CPU
    model so the GPU slots stay free for news conversations and player interviews.
    If the CPU server is not healthy, those jobs fall back to the GPU model.
    Exposes the same interface as LocalLLMClient, so the simulation is unchanged.
    """

    CPU_TYPES_DEFAULT = "daily_intent,reflection"

    def __init__(self, gpu: LocalLLMClient, cpu: Optional[LocalLLMClient] = None):
        self.gpu = gpu
        self.cpu = cpu
        types = os.environ.get("CPU_LLM_TYPES", self.CPU_TYPES_DEFAULT)
        self.cpu_types = {t.strip() for t in types.split(",") if t.strip()}
        self.routed_to_cpu: Dict[str, int] = {}
        self.cpu_fallback: Dict[str, int] = {}

    # --- attributes the rest of the app reads -------------------------------
    @property
    def enabled(self) -> bool:
        return self.gpu.enabled

    @property
    def healthy(self) -> bool:
        return self.gpu.healthy

    @property
    def base_url(self) -> str:
        return self.gpu.base_url

    @property
    def model_name(self) -> str:
        return self.gpu.model_name

    def _cpu_ok(self) -> bool:
        return self.cpu is not None and self.cpu.enabled and self.cpu.check_health()

    def _pick(self, job_type: str) -> LocalLLMClient:
        if job_type in self.cpu_types and self.cpu is not None:
            if self._cpu_ok():
                self.routed_to_cpu[job_type] = self.routed_to_cpu.get(job_type, 0) + 1
                return self.cpu
            self.cpu_fallback[job_type] = self.cpu_fallback.get(job_type, 0) + 1
        return self.gpu

    def check_health(self, force: bool = False) -> bool:
        return self.gpu.check_health(force=force)

    def enqueue(self, *args: Any, **kwargs: Any) -> bool:
        job_type = kwargs.get("job_type") if "job_type" in kwargs else (args[2] if len(args) > 2 else "")
        return self._pick(str(job_type)).enqueue(*args, **kwargs)

    def call_sync(self, *args: Any, **kwargs: Any) -> Optional[Dict[str, Any]]:
        job_type = kwargs.get("job_type") if "job_type" in kwargs else (args[0] if args else "")
        return self._pick(str(job_type)).call_sync(*args, **kwargs)

    def sweep_stale(self) -> int:
        n = self.gpu.sweep_stale()
        if self.cpu is not None:
            n += self.cpu.sweep_stale()
        return n

    def conversation_load(self) -> Tuple[int, int]:
        client = self._pick_readonly("conversation")
        return client.conversation_load()

    def latency_estimate(self) -> float:
        return self._pick_readonly("conversation").latency_estimate()

    def _pick_readonly(self, job_type: str) -> LocalLLMClient:
        if job_type in self.cpu_types and self.cpu is not None and self._cpu_ok():
            return self.cpu
        return self.gpu

    def queue_depth(self) -> int:
        return self.gpu.queue_depth() + (self.cpu.queue_depth() if self.cpu is not None else 0)

    def stop(self) -> None:
        self.gpu.stop()
        if self.cpu is not None:
            self.cpu.stop()

    def stats(self) -> Dict[str, Any]:
        g = self.gpu.stats()
        if self.cpu is None:
            g["cpu_llm"] = {"enabled": False}
            return g
        c = self.cpu.stats()
        merged = dict(g)
        merged["queue_depth"] = g["queue_depth"] + c["queue_depth"]
        merged["max_queue_depth"] = max(g["max_queue_depth"], c["max_queue_depth"])
        merged["total_calls"] = g["total_calls"] + c["total_calls"]
        merged["valid_json_calls"] = g["valid_json_calls"] + c["valid_json_calls"]
        merged["failed_calls"] = g["failed_calls"] + c["failed_calls"]
        merged["valid_json_rate"] = round(merged["valid_json_calls"] / max(1, merged["total_calls"]), 4)
        by_type = dict(g["calls_by_type"])
        for k, v in c["calls_by_type"].items():
            by_type[k] = by_type.get(k, 0) + v
        merged["calls_by_type"] = by_type
        dropped = dict(g["dropped"])
        for k, v in c["dropped"].items():
            dropped[k] = dropped.get(k, 0) + v
        merged["dropped"] = dropped
        merged["dropped_total"] = sum(dropped.values())
        merged["cpu_llm"] = {
            "enabled": True,
            "healthy": c["healthy"],
            "model": c["model"],
            "types": sorted(self.cpu_types),
            "queue_depth": c["queue_depth"],
            "calls_by_type": c["calls_by_type"],
            "avg_latency_by_type_s": c["avg_latency_by_type_s"],
            "valid_json_rate": c["valid_json_rate"],
            "routed_to_cpu": dict(self.routed_to_cpu),
            "fell_back_to_gpu": dict(self.cpu_fallback),
        }
        merged["gpu_calls_by_type"] = g["calls_by_type"]
        return merged


def build_llm() -> Any:
    """GPU client, wrapped with the optional CPU client when CPU_LLM=on."""
    gpu = LocalLLMClient()
    if os.environ.get("CPU_LLM", "off").strip().lower() not in ("1", "on", "true", "yes"):
        return gpu
    cpu = LocalLLMClient(
        base_url=os.environ.get("CPU_LLM_URL", "http://127.0.0.1:8094"),
        model_name=os.environ.get("CPU_LLM_MODEL_NAME", "Qwen3-0.6B-Q4_K_M"),
        workers=1,
    )
    return RoutedLLM(gpu, cpu)

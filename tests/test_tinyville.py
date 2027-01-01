"""Unit and multi-day simulation tests for Tinyville."""
import json
import os
import sys
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from app.embeddings import LocalEmbedder
from app.llm import LocalLLMClient, parse_json_robust
from app.maze import Maze
from app.memory import MemoryStream, score_importance
from app.server import TinyvilleHandler
from app.simulation import TinyvilleSimulation

DATA_DIR = Path(__file__).resolve().parent.parent / "app" / "data"


class TestMazeAndMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.maze = Maze(DATA_DIR / "maze")

    def test_maze_dimensions_and_sectors(self):
        self.assertEqual(self.maze.width, 140)
        self.assertEqual(self.maze.height, 100)
        self.assertIn("Hobbs Cafe", self.maze.all_sectors)
        self.assertIn("Johnson Park", self.maze.all_sectors)

    def test_astar_pathfinding(self):
        start = self.maze.pick_tile("Hobbs Cafe")
        goal = self.maze.pick_tile("Johnson Park")
        path = self.maze.find_path(start, goal)
        self.assertGreater(len(path), 5)
        self.assertEqual(path[0], start)
        self.assertEqual(path[-1], goal)
        for x, y in path:
            self.assertTrue(self.maze.is_walkable(x, y))

    def test_importance_heuristics(self):
        hi = score_importance("Isabella invited Maria to the Valentine's Day party at Hobbs Cafe at 5pm", "chat")
        lo = score_importance("sleeping in bed", "event")
        self.assertGreaterEqual(hi, 8)
        self.assertLessEqual(lo, 3)

    def test_memory_retrieval_and_embedder(self):
        emb = LocalEmbedder(os.environ.get("EMBED_MODEL_DIR", "/tmp/models/minilm"))
        ms = MemoryStream(emb)
        ms.add("Isabella is hosting a Valentine's Day party at Hobbs Cafe on Feb 14 at 5pm", "event", 0)
        ms.add("John brushed his teeth in the bathroom", "event", 5)
        ms.add("Sam Moore is thinking about running for mayor", "event", 10)
        top = ms.retrieve("Valentine's Day party at Hobbs Cafe", sim_min=20, top_k=1)
        self.assertEqual(len(top), 1)
        self.assertIn("Valentine", top[0].description)

    def test_json_parser_strips_think_and_fences(self):
        raw = "<think>reasoning here</think>```json\n{\"reply\": \"Hello!\"}\n```"
        parsed = parse_json_robust(raw)
        self.assertEqual(parsed, {"reply": "Hello!"})


class TestMultiDaySimulation(unittest.TestCase):
    def test_two_day_run_spreads_information_without_crash(self):
        llm = LocalLLMClient(enabled=False)
        emb = LocalEmbedder("/nonexistent-fallback")
        sim = TinyvilleSimulation(DATA_DIR, agent_count=12, llm_client=llm, embedder=emb, seed=7, legacy_diffusion=True)

        initial_spread = {s["id"]: s["count"] for s in sim.spread_metrics()}
        self.assertEqual(initial_spread["valentines_party"], 1)

        # Simulate 36 hours (2160 sim-minutes: Day 1 06:00 -> Day 2 18:00)
        sim.step_sim(2160)

        snap = sim.snapshot()
        self.assertEqual(snap["day"], 2)
        final_spread = {s["id"]: s["count"] for s in snap["spread"]}
        self.assertGreater(final_spread["valentines_party"], initial_spread["valentines_party"])
        # Confirm at least 3 agents learned about the party and feed logged conversations
        self.assertGreaterEqual(final_spread["valentines_party"], 3)
        self.assertGreater(len(snap["feed"]), 5)

    def test_http_endpoints(self):
        llm = LocalLLMClient(enabled=False)
        emb = LocalEmbedder("/nonexistent-fallback")
        sim = TinyvilleSimulation(DATA_DIR, agent_count=8, llm_client=llm, embedder=emb, seed=3)
        TinyvilleHandler.sim = sim
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), TinyvilleHandler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                h = json.loads(r.read().decode())
                self.assertEqual(h["status"], "ok")
                self.assertEqual(h["app"], "tinyville")
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=5) as r:
                st = json.loads(r.read().decode())
                self.assertEqual(st["agent_count"], 8)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/agent/Isabella%20Rodriguez", timeout=5) as r:
                ag = json.loads(r.read().decode())
                self.assertEqual(ag["name"], "Isabella Rodriguez")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/whisper",
                data=json.dumps({"agent": "Maria Lopez", "text": "A jazz band is playing at Johnson Park tonight!"}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                w = json.loads(r.read().decode())
                self.assertTrue(w["ok"])
        finally:
            httpd.shutdown()
            httpd.server_close()


V03_COMBOS = [
    (n, speed, lat)
    for lat in (2.0, 6.0)
    for n in (12, 25)
    for speed in (2, 5)
]


def run_v03_scenario(n, speed, latency, wall_s=120.0):
    """Run the real ticker against a stub model with the given latency."""
    stub = LatencyStub(latency=latency, workers=2)
    emb = LocalEmbedder(os.environ.get("EMBED_MODEL_DIR", "/tmp/models/minilm"))
    sim = TinyvilleSimulation(DATA_DIR, agent_count=n, llm_client=stub, embedder=emb, seed=42)
    sim.speed = speed
    sim.start_background_ticker()
    depths, orphans = [], 0
    longest = 0.0
    line_times = []
    t_end = time.time() + wall_s
    try:
        while time.time() < t_end:
            time.sleep(0.5)
            depths.append(stub.queue_depth())
            now = time.monotonic()
            with sim._lock:
                for ag in sim.agents.values():
                    if ag.chat_partner and ag.active_conv_id not in sim.conversations:
                        orphans += 1
                for c in sim.conversations.values():
                    if c.realtime:
                        longest = max(longest, now - c.requested_at if c.requested_at else 0.0)
                        line_times.append(c.line_s)
        # Stop admitting new work and let waiting pairs finish within their timeouts.
        sim.paused = True
        drain_end = time.time() + sim.conv_timeout_s + 4 * sim.conv_line_s + 1
        while time.time() < drain_end:
            with sim._lock:
                if not any(c.realtime for c in sim.conversations.values()):
                    break
            time.sleep(0.25)
        with sim._lock:
            remaining = sum(1 for c in sim.conversations.values() if c.realtime)
        m = sim.llm_conversation_metrics()
        st = stub.stats()
        result = {
            "n": n, "speed": speed, "latency": latency, "sim_min": sim.sim_min,
            "maxq": max(depths + [st["max_queue_depth"]]), "queue_max": stub.queue_max,
            "calls": st["calls_by_type"], "shown": m["llm_conversations_shown"],
            "discarded": m["llm_conversations_discarded"],
            "avg_wait": m["llm_conversations_avg_wait_s"],
            "timeout_s": sim.conv_timeout_s,
            "convs": sim.conv_counts["template_smalltalk"] + sim.conv_counts["template_news"],
            "target": m["llm_budget"]["target_per_sim_hour"],
            "capacity": m["llm_budget"]["capacity_per_sim_hour"],
            "actual": m["llm_budget"]["actual_calls_per_sim_hour"],
            "orphans": orphans, "remaining": remaining, "longest": round(longest, 2),
            "line_s": sorted(set(line_times)),
            "mismatches": sim.plan_metrics()["activity_location_mismatches"],
        }
    finally:
        sim.stop()
        stub.stop()
    return result


class TestV03AdaptiveBudget(unittest.TestCase):
    """v0.3: adaptive LLM budget and smooth LLM conversations under stub latency."""

    results = {}

    @classmethod
    def setUpClass(cls):
        # The eight scenarios mostly wait on the stub, so run them side by side
        # to keep the CI build short.
        import subprocess
        from concurrent.futures import ThreadPoolExecutor

        root = str(DATA_DIR.parent.parent)
        code = (
            "import json, sys; sys.path[:0] = [sys.argv[1], sys.argv[1] + '/tests'];"
            "from test_tinyville import run_v03_scenario;"
            "r = run_v03_scenario(int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]));"
            "print('V03RESULT ' + json.dumps(r))"
        )

        def one(combo):
            n, speed, lat = combo
            proc = subprocess.run(
                [sys.executable, "-c", code, root, str(n), str(speed), str(lat)],
                cwd=root, capture_output=True, text=True, timeout=400,
            )
            for line in proc.stdout.splitlines():
                if line.startswith("V03RESULT "):
                    return json.loads(line[len("V03RESULT "):])
            return {"error": (proc.stdout[-1000:] + proc.stderr[-3000:])}

        with ThreadPoolExecutor(max_workers=4) as pool:
            cls.results = dict(zip(V03_COMBOS, pool.map(one, V03_COMBOS)))

    def _run(self, n, speed, latency):
        r = self.results[(n, speed, latency)]
        self.assertNotIn("error", r, r.get("error"))
        print("v03 " + json.dumps(r, sort_keys=True), flush=True)
        self.assertLessEqual(r["maxq"], r["queue_max"])
        self.assertLessEqual(r["maxq"], 5)
        shown, discarded = r["shown"], r["discarded"]
        self.assertGreater(shown, 0, "expected some LLM conversations")
        self.assertGreaterEqual(shown / (shown + discarded), 0.95)
        self.assertEqual(r["orphans"], 0)
        self.assertEqual(r["remaining"], 0)
        self.assertLessEqual(r["longest"], r["timeout_s"] + 4 * 3.0 + 1.0)
        for t in r["line_s"]:
            self.assertTrue(2.0 <= t <= 3.0, t)
        self.assertGreater(r["target"], 0)
        self.assertAlmostEqual(r["target"] / r["capacity"], 0.80 if n > 12 else 0.45, delta=0.01)
        self.assertLessEqual(r["avg_wait"], r["timeout_s"])
        self.assertEqual(r["mismatches"], 0)

    def test_v03_12_agents_speed_2_latency_2(self):
        self._run(12, 2, 2.0)

    def test_v03_12_agents_speed_5_latency_2(self):
        self._run(12, 5, 2.0)

    def test_v03_25_agents_speed_2_latency_2(self):
        self._run(25, 2, 2.0)

    def test_v03_25_agents_speed_5_latency_2(self):
        self._run(25, 5, 2.0)

    def test_v03_12_agents_speed_2_latency_6(self):
        self._run(12, 2, 6.0)

    def test_v03_12_agents_speed_5_latency_6(self):
        self._run(12, 5, 6.0)

    def test_v03_25_agents_speed_2_latency_6(self):
        self._run(25, 2, 6.0)

    def test_v03_25_agents_speed_5_latency_6(self):
        self._run(25, 5, 6.0)


class TestV03TimeoutAndHealth(unittest.TestCase):
    def test_timeout_releases_pair_and_late_reply_is_ignored(self):
        stub = LatencyStub(latency=1.0, workers=2)
        sim = TinyvilleSimulation(DATA_DIR, agent_count=12, llm_client=stub,
                                  embedder=LocalEmbedder("/nonexistent"), seed=3)
        try:
            a = sim.agents["Maria Lopez"]
            b = sim.agents["Klaus Mueller"]
            sim.conv_timeout_s = 0.3
            sim.conv_line_s = 0.2
            sim._start_conversation(a, b, sim._day(), [])
            conv = sim.conversations[a.active_conv_id]
            self.assertTrue(conv.realtime)
            self.assertEqual(conv.llm_state, "queued")
            sim.start_background_ticker()
            sim.paused = True
            time.sleep(1.8)
            with sim._lock:
                self.assertIsNone(a.chat_partner)
                self.assertIsNone(b.chat_partner)
                self.assertNotIn(conv.conv_id, sim.conversations)
            m = sim.llm_conversation_metrics()
            self.assertEqual(m["llm_conversations_shown"], 0)
            self.assertEqual(m["llm_conversations_discarded"], 1)
            self.assertEqual(m["llm_conversations_timeouts"], 1)
        finally:
            sim.stop()
            stub.stop()

    def test_v03_reflections_run_when_gpu_is_idle(self):
        stub = LatencyStub(latency=0.2, workers=2)
        sim = TinyvilleSimulation(DATA_DIR, agent_count=12, llm_client=stub,
                                  embedder=LocalEmbedder("/nonexistent"), seed=3)
        try:
            day = sim._day()
            for name in sim.agent_order[:3]:
                ag = sim.agents[name]
                ag.memory.add(f"{ag.first_name} walked through Johnson Park today.", kind="chat", sim_min=0)
                ag.memory.add(f"{ag.first_name} talked about coffee at Hobbs Cafe.", kind="chat", sim_min=0)
                sim._reflect(ag, day)
            end = time.time() + 5
            while time.time() < end:
                time.sleep(0.2)
                with sim._lock:
                    sim._budget_tokens = 2.0
                    sim._drain_reflections(day)
                    done = sum(1 for name in sim.agent_order[:3] for node in sim.agents[name].memory.nodes
                               if node.description == "Today was a good day in town.")
                if done == 3:
                    break
            self.assertEqual(done, 3)
        finally:
            sim.stop()
            stub.stop()

    def test_v03_health_reports_metrics(self):
        llm = LocalLLMClient(enabled=False)
        sim = TinyvilleSimulation(DATA_DIR, agent_count=12, llm_client=llm, embedder=LocalEmbedder("/nonexistent"), seed=3)
        TinyvilleHandler.sim = sim
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), TinyvilleHandler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                h = json.loads(r.read().decode())
            self.assertEqual(h["version"], "0.4.3")
            for key in ("llm_conversations_shown", "llm_conversations_discarded",
                        "llm_conversations_avg_wait_s", "llm_budget"):
                self.assertIn(key, h)
                self.assertIn(key, h["llm"])
            self.assertIn("target_per_sim_hour", h["llm_budget"])
            self.assertIn("actual_calls_per_sim_hour", h["llm_budget"])
        finally:
            httpd.shutdown()
            httpd.server_close()


class TestV031NightlyReflections(unittest.TestCase):
    def _night(self, n, live):
        emb = LocalEmbedder(os.environ.get("EMBED_MODEL_DIR", "/tmp/models/minilm"))
        sim = TinyvilleSimulation(DATA_DIR, agent_count=n, llm_client=LocalLLMClient(enabled=False), embedder=emb, seed=42)
        self.addCleanup(sim.stop)
        while sim._mod() != 21 * 60 + 29:
            sim.step_one_minute()
        if live:
            # Enable live background mode; paused ticker leaves time under test control.
            sim.paused = True
            sim.start_background_ticker()

        threads = set()
        compute = sim._compute_reflection

        def tracked(snap):
            threads.add(threading.current_thread().name)
            # Even when MiniLM is unavailable (CI), make the cost of a reflection visible.
            time.sleep(0.01)
            return compute(snap)

        sim._compute_reflection = tracked
        ticks = []
        for _ in range(n * 4 + 10):
            t = time.perf_counter()
            sim.step_one_minute()
            ticks.append((time.perf_counter() - t) * 1000.0)
            if live:
                end = time.time() + 1.0
                while time.time() < end:
                    state = sim.__dict__.get("_reflection_work")
                    if not state or not state["inflight"] or not state["results"].empty():
                        break
                    time.sleep(0.005)

        counts = [
            sum(1 for m in ag.memory.nodes if m.description.startswith("Looking back on today"))
            for ag in sim.agents.values()
        ]
        print(f"night n={n} live={live} backend={emb.backend} max_tick_ms={max(ticks):.2f} "
              f"2130_ms={ticks[0]:.2f} reflections={sum(counts)}", flush=True)
        self.assertEqual(counts, [1] * n)
        self.assertLess(max(ticks), 60.0, f"{n} agents")
        if live:
            self.assertEqual(threads, {"nightly-reflection"})
        return sim

    def test_nightly_reflections_background_12_agents(self):
        self._night(12, True)

    def test_nightly_reflections_background_25_agents(self):
        self._night(25, True)

    def test_nightly_reflections_spread_during_manual_steps(self):
        self._night(12, False)

    def test_reset_discards_background_reflection(self):
        sim = TinyvilleSimulation(DATA_DIR, agent_count=12, llm_client=LocalLLMClient(enabled=False),
                                  embedder=LocalEmbedder("/nonexistent"), seed=42)
        self.addCleanup(sim.stop)
        for ag in sim.agents.values():
            ag.memory.add(f"{ag.first_name} visited the library.", kind="chat", sim_min=0)
            ag.memory.add(f"{ag.first_name} bought bread at the market.", kind="chat", sim_min=0)
        sim.paused = True
        sim.start_background_ticker()
        with sim._lock:
            sim._nightly_reflection_tick(sim._day(), 21 * 60 + 30)
            old_agents = list(sim.agents.values())
            sim.reset(12)
        end = time.time() + 2
        while time.time() < end and sim._reflection_work["results"].empty():
            time.sleep(0.01)
        with sim._lock:
            sim._nightly_reflection_tick(sim._day(), sim._mod())
            self.assertFalse(any(m.description.startswith("Looking back on today")
                                 for ag in list(sim.agents.values()) + old_agents
                                 for m in ag.memory.nodes))

    def test_spare_budget_allows_more_repeat_conversations(self):
        stub = LatencyStub(latency=0.05, workers=2)
        sim = TinyvilleSimulation(DATA_DIR, agent_count=12, llm_client=stub,
                                  embedder=LocalEmbedder("/nonexistent"), seed=3)
        self.addCleanup(stub.stop)
        self.addCleanup(sim.stop)
        a, b = sim.agents["Maria Lopez"], sim.agents["Klaus Mueller"]
        day = sim._day()
        a.llm_pair_days[(b.name, day)] = sim.llm_conv_per_pair_day
        sim._budget_tokens = 2.0
        self.assertTrue(sim._llm_conv_allowed(a, b, day))
        sim._budget_tokens = 1.0
        sim._budget_t = time.monotonic()
        self.assertFalse(sim._llm_conv_allowed(a, b, day))
        sim._budget_tokens = 2.0
        a.llm_pair_days[(b.name, day)] = sim.llm_conv_per_pair_day * 2
        self.assertFalse(sim._llm_conv_allowed(a, b, day))


if __name__ == "__main__":
    unittest.main()


import heapq
import time


class LatencyStub(LocalLLMClient):
    """Fake llama.cpp: each call takes ``latency`` seconds on one of ``workers`` slots."""

    def __init__(self, latency: float = 6.0, workers: int = 2):
        self.latency = latency
        super().__init__(workers=workers, enabled=True)

    def check_health(self, force: bool = False) -> bool:
        self.healthy = True
        return True

    def call_sync(self, job_type, system_prompt, user_prompt, schema_name, schema, max_tokens=120, temperature=0.7):
        time.sleep(self.latency)
        with self._lock:
            self.total_calls += 1
            self.valid_json_calls += 1
            self.calls_by_type[job_type] = self.calls_by_type.get(job_type, 0) + 1
        if job_type == "daily_intent":
            n = max(1, user_prompt.count("\n"))
            return {"intents": ["Spend the day well and chat with neighbours."] * min(6, n)}
        if job_type == "conversation":
            return {"turns": ["Did you hear the news?", "Yes, tell me more!", "See you there."]}
        if job_type == "reflection":
            return {"insight": "Today was a good day in town."}
        return {"reply": "Hello!"}


class TestBudgetAndCast(unittest.TestCase):
    def _sim(self, n, seed=42, llm=None):
        emb = LocalEmbedder(os.environ.get("EMBED_MODEL_DIR", "/tmp/models/minilm"))
        return TinyvilleSimulation(DATA_DIR, agent_count=n, llm_client=llm or LocalLLMClient(enabled=False), embedder=emb, seed=seed)

    def test_default_is_full_25_and_12_is_story_cast(self):
        sim = TinyvilleSimulation(
            DATA_DIR, llm_client=LocalLLMClient(enabled=False),
            embedder=LocalEmbedder("/nonexistent"), seed=1)
        self.assertEqual(sim.agent_count, 25)
        light = self._sim(12)
        self.assertEqual(light.agent_count, 12)
        for name in ("Isabella Rodriguez", "Maria Lopez", "Klaus Mueller", "Ayesha Khan", "Hailey Johnson",
                     "Sam Moore", "Jennifer Moore", "Tom Moreno", "Latoya Williams", "John Lin", "Mei Lin", "Eddy Lin"):
            self.assertIn(name, light.agent_order)

    def test_destinations_are_reachable(self):
        sim = self._sim(25)
        sim.step_sim(24 * 60)
        for ag in sim.agents.values():
            self.assertIn(ag.tile, sim.maze.main_component, ag.name)

    def test_activity_matches_location(self):
        for n in (12, 25):
            sim = self._sim(n)
            bad = 0
            for _ in range(2 * 24 * 60):
                sim.step_sim(1)
                bad += sim.plan_metrics()["activity_location_mismatches"]
            self.assertEqual(bad, 0, f"{n} agents")
            self.assertEqual(sim.plan_metrics()["fresh_plan_share"], 1.0)

    def test_diffusion_percentages_near_paper(self):
        # Paper: party 13/25 = 52%, Sam's mayoral run 8/25 = 32% (end of the 2-day run).
        for n in (12, 25):
            party, mayor = [], []
            for seed in (42, 7, 99, 5, 11):
                sim = self._sim(n, seed=seed)
                sim.legacy_diffusion = True
                sim.step_sim(2 * 24 * 60)
                sp = {x["id"]: x["count"] for x in sim.spread_metrics()}
                party.append(100 * sp["valentines_party"] / n)
                mayor.append(100 * sp["mayoral_election"] / n)
            ap, am = sum(party) / len(party), sum(mayor) / len(mayor)
            self.assertGreater(ap, 25, f"{n} party {ap}")
            self.assertLess(ap, 90, f"{n} party {ap}")
            self.assertGreater(am, 15, f"{n} mayor {am}")
            self.assertLess(am, 80, f"{n} mayor {am}")

    def _latency_run(self, n, speed, wall_s):
        stub = LatencyStub(latency=6.0, workers=2)
        sim = self._sim(n, llm=stub)
        sim.speed = speed
        sim.start_background_ticker()
        depths, fresh = [], []
        t_end = time.time() + wall_s
        try:
            while time.time() < t_end:
                time.sleep(1.0)
                depths.append(stub.queue_depth())
                fresh.append(sim.plan_metrics()["fresh_plan_share"])
        finally:
            if hasattr(sim, "stop"):
                sim.stop()
            stub.stop()
        return sim, stub, depths, fresh

    def test_latency_budget_25_agents_speed_2(self):
        sim, stub, depths, fresh = self._latency_run(25, 2, 150)
        self.assertLessEqual(max(depths), stub.queue_max)
        self.assertEqual(min(fresh), 1.0)
        self.assertEqual(sim.plan_metrics()["activity_location_mismatches"], 0)
        # Legacy comparison mode checks code-level diffusion after the latency soak.
        sim.legacy_diffusion = True
        sim.step_sim(max(0, 2 * 24 * 60 - sim.sim_min))
        sp = {x["id"]: x["count"] for x in sim.spread_metrics()}
        self.assertGreater(sp["valentines_party"], 1)
        self.assertGreater(sp["mayoral_election"], 5)
        print("latency25", stub.stats()["calls_by_type"], "maxq", max(depths), "spread", sp, "sim_min", sim.sim_min)

    def test_latency_budget_12_agents_speed_5(self):
        sim, stub, depths, fresh = self._latency_run(12, 5, 120)
        self.assertLessEqual(max(depths), stub.queue_max)
        self.assertEqual(min(fresh), 1.0)
        print("latency12", stub.stats()["calls_by_type"], "maxq", max(depths), "sim_min", sim.sim_min)

    def test_soak_seven_days_memory_bounded(self):
        sim = self._sim(25)
        sim.step_sim(2 * 24 * 60)
        early = sim.memory_metrics()
        sim.step_sim(5 * 24 * 60)
        late = sim.memory_metrics()
        self.assertLessEqual(late["memory_nodes"], 25 * 400)
        self.assertLessEqual(late["embed_cache"], 2048)
        self.assertLess(late["memory_nodes"], early["memory_nodes"] * 3 + 100)


class _SyncStubLLM(LocalLLMClient):
    """Synchronous stub LLM for deterministic v0.4 unit tests."""

    def __init__(self, handler):
        super().__init__(enabled=True, workers=1)
        self.stop()
        self.healthy = True
        self._handler = handler
        self.seen = []

    def check_health(self, force=False):
        return True

    def enqueue(self, priority, job_key, job_type, system_prompt, user_prompt, schema_name, schema, max_tokens, callback, stale=None, on_drop=None, grammar=None):
        self.seen.append({
            "priority": priority,
            "job_type": job_type,
            "user_prompt": user_prompt,
            "schema_name": schema_name,
            "schema": schema,
            "grammar": grammar,
        })
        self.total_calls += 1
        self.valid_json_calls += 1
        self.calls_by_type[job_type] = self.calls_by_type.get(job_type, 0) + 1
        self.latency_by_type[job_type] = self.latency_by_type.get(job_type, 0.0) + 0.5
        res = self._handler(job_type, user_prompt, schema, grammar)
        callback(res)
        return True


class TestV04FaithfulRoles(unittest.TestCase):
    def test_v04_hobbs_salience_bug_fixed(self):
        hobbs = score_importance("Isabella Rodriguez and Sam Moore made small talk at Hobbs Cafe.", "chat")
        other = score_importance("Isabella Rodriguez and Sam Moore made small talk at Oak Hill College.", "chat")
        party = score_importance("Isabella invited Maria to her Valentine's Day party!", "chat")
        self.assertEqual(hobbs, other)
        self.assertLessEqual(hobbs, 6)
        self.assertGreaterEqual(party, 8)

    def test_v04_template_chats_do_not_spread_news(self):
        llm = LocalLLMClient(enabled=False)
        emb = LocalEmbedder("/nonexistent-fallback")
        sim = TinyvilleSimulation(DATA_DIR, agent_count=12, llm_client=llm, embedder=emb, seed=42)
        self.assertFalse(sim.legacy_diffusion)
        init_sp = {s["id"]: s["count"] for s in sim.spread_metrics()}
        sim.step_sim(2160)
        end_sp = {s["id"]: s["count"] for s in sim.spread_metrics()}
        self.assertEqual(end_sp["valentines_party"], init_sp["valentines_party"])
        self.assertEqual(end_sp["mayoral_election"], init_sp["mayoral_election"])

    def test_v04_emergent_diffusion_and_rsvp_decline(self):
        def handler(jtype, prompt, schema, grammar):
            if jtype == "conversation":
                return {
                    "turns": ["Come to my Valentine's Day party at Hobbs Cafe!", "Thanks Isabella, but I have to study and must decline."],
                    "summary": "Isabella invited Maria to the Valentine's party, and Maria politely declined.",
                    "mentions_party": True,
                    "mentions_mayor": False,
                    "rsvp": "decline",
                    "replan_sector": "stay",
                    "rel_delta": "warmer",
                    "rel_note": "warm invite despite busy schedule",
                    "poignancy": 8,
                }
            return None

        llm = _SyncStubLLM(handler)
        emb = LocalEmbedder("/nonexistent-fallback")
        sim = TinyvilleSimulation(DATA_DIR, agent_count=12, llm_client=llm, embedder=emb, seed=42)
        sim.llm_adaptive = False
        isa = sim.agents["Isabella Rodriguez"]
        maria = sim.agents["Maria Lopez"]
        sim._start_conversation(isa, maria, day_idx=1, news=[], force_llm=True)
        self.assertTrue(maria.knows_party)
        self.assertEqual(maria.party_rsvp, "decline")
        self.assertFalse(maria.attending_party)
        self.assertFalse(any(b.source == "invite" for b in maria.daily_plan))
        sp = {s["id"]: s for s in sim.spread_metrics()}["valentines_party"]
        self.assertEqual(sp["count"], 2)
        self.assertEqual(sp["attending"], 1)
        self.assertEqual(sp["declined"], 1)

    def test_v04_conversation_memory_grounding_and_writeback(self):
        def handler(jtype, prompt, schema, grammar):
            if jtype == "conversation":
                return {
                    "turns": ["Did you see the jazz quartet rehearsing at Johnson Park?", "Yes, they sounded wonderful near the fountain!"],
                    "summary": "Talked about a jazz quartet rehearsing at Johnson Park.",
                    "mentions_party": False,
                    "mentions_mayor": False,
                    "rsvp": "none",
                    "replan_sector": "Johnson Park",
                    "rel_delta": "warmer",
                    "rel_note": "shared love of live jazz",
                    "poignancy": 7,
                }
            return None

        llm = _SyncStubLLM(handler)
        emb = LocalEmbedder("/nonexistent-fallback")
        sim = TinyvilleSimulation(DATA_DIR, agent_count=12, llm_client=llm, embedder=emb, seed=42)
        sim.llm_adaptive = False
        a = sim.agents["Maria Lopez"]
        b = sim.agents["Klaus Mueller"]
        a.memory.add("Maria wants to tell Klaus Mueller about the jazz quartet rehearsing near the park fountain.", "event", 10, importance=10)
        sim._start_conversation(a, b, day_idx=0, news=[], force_llm=True)

        conv_calls = [x for x in llm.seen if x["job_type"] == "conversation"]
        self.assertEqual(len(conv_calls), 1)
        # Retrieved memory must appear in prompt
        self.assertIn("jazz quartet", conv_calls[0]["user_prompt"].lower())
        # Spoken line & summary must be saved into listener's memory and retrievable
        b_mems = b.memory.retrieve("jazz quartet fountain", sim.sim_min, top_k=3)
        self.assertTrue(any("jazz quartet" in m.description.lower() for m in b_mems))
        # Post-conversation replan_sector must update listener's plan
        self.assertTrue(any(bl.source == "llm_replan" and bl.sector == "Johnson Park" for bl in b.daily_plan))

    def test_v04_constrained_destination_and_plan_override(self):
        def handler(jtype, prompt, schema, grammar):
            if jtype == "daily_intent":
                k = schema["properties"]["plans"]["minItems"]
                return {
                    "plans": [
                        {
                            "intent": "Meet friends at Johnson Park this afternoon",
                            "wake_hour": 7,
                            "override_hour": 15,
                            "override_sector": "Johnson Park",
                            "override_activity": "sketching by the pond",
                            "party_rsvp": "none",
                        }
                        for _ in range(k)
                    ]
                }
            if jtype == "destination":
                ags = schema["properties"]["choices"]["items"]["properties"]["agent"]["enum"]
                return {
                    "choices": [
                        {"agent": n, "sector": "The Rose and Crown Pub", "arena": "bar", "activity": "chatting over tea"}
                        for n in ags
                    ]
                }
            return None

        llm = _SyncStubLLM(handler)
        emb = LocalEmbedder("/nonexistent-fallback")
        sim = TinyvilleSimulation(DATA_DIR, agent_count=12, llm_client=llm, embedder=emb, seed=42)
        sim.llm_adaptive = False
        sim._maybe_request_intents(0, 500)
        ag = sim.agents[sim.agent_order[0]]
        self.assertTrue(any(b.source == "llm_plan" and b.sector == "Johnson Park" for b in ag.daily_plan))
        sim._maybe_request_destinations(0, 9 * 60 + 15)
        self.assertTrue(any(b.source == "llm_dest" and b.sector == "The Rose and Crown Pub" for b in ag.daily_plan))

    def test_v04_decide_to_talk_gbnf_skip_and_accept(self):
        decisions = iter([{"talk": False, "topic": "none"}, {"talk": True, "topic": "party"}])

        def handler(jtype, prompt, schema, grammar):
            if jtype == "decide_to_talk":
                self.assertIsNotNone(grammar)
                self.assertIn("smalltalk", grammar)
                self.assertIn(r'"{\"talk\":"', grammar)
                self.assertIn(r'",\"topic\":\"', grammar)
                return next(decisions)
            if jtype == "conversation":
                return {
                    "turns": ["Hey Maria, come to my Valentine's party!", "Count me in!"],
                    "summary": "Isabella invited Maria to the party and Maria accepted.",
                    "mentions_party": True,
                    "mentions_mayor": False,
                    "rsvp": "attend",
                    "replan_sector": "stay",
                    "rel_delta": "warmer",
                    "rel_note": "excited about party",
                    "poignancy": 9,
                }
            return None

        llm = _SyncStubLLM(handler)
        emb = LocalEmbedder("/nonexistent-fallback")
        sim = TinyvilleSimulation(DATA_DIR, agent_count=12, llm_client=llm, embedder=emb, seed=42)
        sim.llm_adaptive = False
        isa = sim.agents["Isabella Rodriguez"]
        maria = sim.agents["Maria Lopez"]
        # First decision: talk=False -> no conversation started
        sim._enqueue_decide_to_talk(isa, maria, day_idx=0)
        self.assertEqual(len(sim.conversations), 0)
        self.assertFalse(maria.knows_party)
        # Second decision: talk=True -> conversation started, Maria learns & attends
        sim._enqueue_decide_to_talk(isa, maria, day_idx=1)
        self.assertEqual(len(sim.conversations), 1)
        self.assertTrue(maria.knows_party)
        self.assertTrue(maria.attending_party)

    def test_v04_relationship_notes_and_valence(self):
        def handler(jtype, prompt, schema, grammar):
            if jtype == "conversation":
                return {
                    "turns": ["Please keep the noise down!", "Fine, I will leave."],
                    "summary": "Had a tense exchange over noise.",
                    "mentions_party": False,
                    "mentions_mayor": False,
                    "rsvp": "none",
                    "replan_sector": "stay",
                    "rel_delta": "cooler",
                    "rel_note": "tense argument over noise",
                    "poignancy": 7,
                }
            return None

        llm = _SyncStubLLM(handler)
        emb = LocalEmbedder("/nonexistent-fallback")
        sim = TinyvilleSimulation(DATA_DIR, agent_count=12, llm_client=llm, embedder=emb, seed=42)
        sim.llm_adaptive = False
        a = sim.agents["Tom Moreno"]
        b = sim.agents["Sam Moore"]
        before = sim.relationships.get(a.name, b.name)
        sim._start_conversation(a, b, day_idx=0, news=[], force_llm=True)
        after = sim.relationships.get(a.name, b.name)
        self.assertLess(after, before)
        self.assertEqual(sim.relationships.get_note(a.name, b.name), "tense argument over noise")
        detail = sim.agent_detail(a.name)
        self.assertTrue(any(r["name"] == b.name and r["note"] == "tense argument over noise" for r in detail["relationships"]))

    def test_v04_health_role_metrics_and_version(self):
        llm = LocalLLMClient(enabled=False)
        emb = LocalEmbedder("/nonexistent-fallback")
        sim = TinyvilleSimulation(DATA_DIR, agent_count=8, llm_client=llm, embedder=emb, seed=3)
        TinyvilleHandler.sim = sim
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), TinyvilleHandler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                h = json.loads(r.read().decode())
                self.assertEqual(h["version"], "0.4.3")
                self.assertIn("roles", h["llm"])
                for role in ("conversation", "decide_to_talk", "destination", "daily_intent", "reflection", "poignancy", "interview"):
                    self.assertIn(role, h["llm"]["roles"])
                    self.assertIn("fallback_rate", h["llm"]["roles"][role])
                self.assertFalse(h["llm"]["legacy_diffusion"])
                self.assertEqual(h["spread"][0]["attending"], sum(a.attending_party for a in sim.agents.values()))
                self.assertEqual(h["spread"][0]["declined"], 0)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_v04_stale_drop_callback_does_not_deadlock(self):
        llm = LocalLLMClient(enabled=True, workers=1)
        # Hold the worker until the stale job is queued.
        with llm._cond:
            llm._interviews_active = 1
        sim_lock = threading.Lock()
        dropped = threading.Event()
        callback_entered = threading.Event()

        def on_drop(_reason):
            callback_entered.set()
            with sim_lock:
                dropped.set()

        try:
            with sim_lock:
                ok = llm.enqueue(
                    priority=2, job_key="stale-test", job_type="decide_to_talk",
                    system_prompt="", user_prompt="", schema_name="test", schema={},
                    max_tokens=10, callback=lambda _res: None,
                    stale=lambda: True, on_drop=on_drop,
                )
                self.assertTrue(ok)
                with llm._cond:
                    llm._interviews_active = 0
                    llm._cond.notify_all()
                self.assertTrue(callback_entered.wait(2.0))
                # The simulation holds its own lock while inspecting the queue.
                acquired = llm._lock.acquire(timeout=2.0)
                if acquired:
                    llm._lock.release()
                self.assertTrue(acquired, "drop callback ran while holding the queue lock")
            self.assertTrue(dropped.wait(2.0))
        finally:
            llm.stop()

    def test_v04_structured_roles_send_compact_grammars(self):
        import io
        from unittest.mock import patch
        from app.llm import conversation_schema, daily_plan_batch_schema, destination_batch_schema, poignancy_batch_schema

        llm = LocalLLMClient(enabled=True, workers=1)
        sent = []

        def fake_open(req, timeout=None):
            sent.append(json.loads(req.data))
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": "{\"ok\":true}"}}]}).encode())

        cases = [
            ("conversation", conversation_schema(["Hobbs Cafe", "Oak Hill College"])),
            ("daily_intent", daily_plan_batch_schema(2, ["Hobbs Cafe"])),
            ("destination", destination_batch_schema(["Maria Lopez"], ["Hobbs Cafe"], ["cafe"])),
            ("poignancy", poignancy_batch_schema([1, 2])),
        ]
        try:
            with patch.object(llm, "check_health", return_value=True), patch("urllib.request.urlopen", side_effect=fake_open):
                for role, schema in cases:
                    self.assertEqual(llm.call_sync(role, "s", "u", role, schema, 200), {"ok": True})
            self.assertEqual(len(sent), len(cases))
            for payload in sent:
                self.assertNotIn("response_format", payload)
                grammar = payload["grammar"]
                self.assertTrue(grammar.startswith("root ::= "))
            self.assertIn("Hobbs Cafe", sent[0]["grammar"])
            self.assertIn("Oak Hill College", sent[0]["grammar"])
        finally:
            llm.stop()


    def test_v041_oakwood_json_repair_truncation_and_salvage(self):
        raw1 = '{"turns":["How is your research going?","Going well, thanks!"],"summary":"They chatted about research'
        parsed1 = parse_json_robust(raw1)
        self.assertIsNotNone(parsed1)
        self.assertEqual(parsed1["turns"], ["How is your research going?", "Going well, thanks!"])

        raw2 = '{"turns":["Hello Maria","I am working on my comp'
        parsed2 = parse_json_robust(raw2)
        self.assertIsNotNone(parsed2)
        self.assertEqual(parsed2["turns"], ["Hello Maria"])

        raw3 = '{"plans":[{"intent":"study physics","wake_hour":8},{"intent":"paint","wake_hour":7'
        parsed3 = parse_json_robust(raw3)
        self.assertIsNotNone(parsed3)
        self.assertEqual(len(parsed3["plans"]), 2)

    def test_v041_dialogue_first_flag_grounding(self):
        def handler(jtype, prompt, schema, grammar):
            if jtype == "conversation":
                return {
                    "turns": ["Nice weather at the cafe today!", "Yes, the coffee smells great."],
                    "summary": "Chatted about weather and coffee.",
                    "replan_sector": "stay",
                    "rel_delta": "warmer",
                    "rel_note": "friendly coffee chat",
                    "poignancy": 3,
                    "mentions_party": True,
                    "mentions_mayor": True,
                    "rsvp": "attend",
                }
            return None

        llm = _SyncStubLLM(handler)
        emb = LocalEmbedder("/nonexistent-fallback")
        sim = TinyvilleSimulation(DATA_DIR, agent_count=12, llm_client=llm, embedder=emb, seed=42)
        sim.llm_adaptive = False
        isa = sim.agents["Isabella Rodriguez"]
        maria = sim.agents["Maria Lopez"]
        sim._start_conversation(isa, maria, day_idx=0, news=[], force_llm=True)
        self.assertFalse(maria.knows_party)
        self.assertFalse(maria.attending_party)
        self.assertFalse(maria.knows_mayor)

    def test_v041_batched_rsvp_resolution_attend_and_decline(self):
        def handler(jtype, prompt, schema, grammar):
            if jtype == "rsvp":
                ags = schema["properties"]["decisions"]["items"]["properties"]["agent"]["enum"]
                return {
                    "decisions": [
                        {"agent": n, "reason": "free at 5pm" if i == 0 else "busy studying", "rsvp": "attend" if i == 0 else "decline"}
                        for i, n in enumerate(ags)
                    ]
                }
            return None

        llm = _SyncStubLLM(handler)
        emb = LocalEmbedder("/nonexistent-fallback")
        sim = TinyvilleSimulation(DATA_DIR, agent_count=12, llm_client=llm, embedder=emb, seed=42)
        sim.llm_adaptive = False
        maria = sim.agents["Maria Lopez"]
        klaus = sim.agents["Klaus Mueller"]
        for ag in (maria, klaus):
            ag.knows_party = True
            ag.party_rsvp = "maybe"
        sim._maybe_resolve_rsvps(day_idx=1, mod=13 * 60)
        self.assertEqual(maria.party_rsvp, "attend")
        self.assertTrue(maria.attending_party)
        self.assertEqual(klaus.party_rsvp, "decline")
        self.assertFalse(klaus.attending_party)
        sp = {s["id"]: s for s in sim.spread_metrics()}["valentines_party"]
        self.assertEqual(sp["declined"], 1)

    def test_v041_midday_reflection_off_tick_and_hourly_destinations(self):
        llm = LocalLLMClient(enabled=False)
        emb = LocalEmbedder("/nonexistent-fallback")
        sim = TinyvilleSimulation(DATA_DIR, agent_count=12, llm_client=llm, embedder=emb, seed=42)
        sim.llm_adaptive = False
        sim.llm.enabled = True
        sim.llm.healthy = True
        ag = sim.agents[sim.agent_order[0]]
        for i in range(5):
            ag.memory.add(f"Significant event number {i} happened in town.", "event", i, importance=8)
        ag.memory.importance_accumulator = 200
        sim._ticker_thread = threading.current_thread()
        sim._maybe_midday_reflection(day_idx=0, mod=12 * 60)
        self.assertEqual(len(sim.__dict__.get("_midday_reflection_jobs", [])), 1)
        sim._ticker_thread = None

    def test_v043_entrypoint_disables_llama_host_prompt_cache(self):
        text = (DATA_DIR.parent.parent / "scripts" / "entrypoint.sh").read_text()
        self.assertIn("--cache-ram ${LLAMA_CACHE_RAM:-0}", text)
        self.assertEqual(text.count("llama-server -m"), 1)

    def test_v042_large_town_has_bounded_conversation_queue(self):
        llm = _SyncStubLLM(lambda *args: None)
        sim = TinyvilleSimulation(DATA_DIR, agent_count=25, llm_client=llm,
                                  embedder=LocalEmbedder("/nonexistent-fallback"), seed=42)
        a, b = sim.agents[sim.agent_order[0]], sim.agents[sim.agent_order[1]]
        sim._llm_latency = lambda: 3.0
        load = [2]
        sim._llm_load = lambda: (load[0], 2)
        sim._has_nearby_priority = lambda *args: False
        self.assertTrue(sim._want_llm_conversation(a, b, 0, False))
        load[0] = 3
        self.assertFalse(sim._want_llm_conversation(a, b, 0, False))
        load[0] = 2
        sim._llm_latency = lambda: 8.0
        self.assertFalse(sim._want_llm_conversation(a, b, 0, False))

    def test_v042_rsvp_retries_after_failed_day_two_decision(self):
        attempts = []

        def handler(jtype, prompt, schema, grammar):
            if jtype != "rsvp":
                return None
            attempts.append(prompt)
            if len(attempts) == 1:
                return None
            return {"decisions": [{"agent": "Maria Lopez", "reason": "busy studying", "rsvp": "decline"}]}

        llm = _SyncStubLLM(handler)
        sim = TinyvilleSimulation(DATA_DIR, agent_count=25, llm_client=llm,
                                  embedder=LocalEmbedder("/nonexistent-fallback"), seed=42)
        maria = sim.agents["Maria Lopez"]
        maria.knows_party = True
        maria.party_rsvp = "maybe"
        sim._maybe_resolve_rsvps(1, 13 * 60)
        self.assertEqual(maria.party_rsvp, "maybe")
        sim._maybe_resolve_rsvps(1, 14 * 60)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(maria.party_rsvp, "decline")

    def test_v041_template_chat_queues_poignancy(self):
        def handler(jtype, prompt, schema, grammar):
            if jtype == "poignancy":
                ids = schema["properties"]["scores"]["items"]["properties"]["id"]["enum"]
                return {"scores": [{"id": i, "score": 3} for i in ids]}
            return None

        llm = _SyncStubLLM(handler)
        emb = LocalEmbedder("/nonexistent-fallback")
        sim = TinyvilleSimulation(DATA_DIR, agent_count=12, llm_client=llm, embedder=emb, seed=42)
        sim.llm_adaptive = False
        sim.llm_conv_enabled = False
        a, b = sim.agents["Maria Lopez"], sim.agents["Klaus Mueller"]
        for _ in range(3):
            sim._start_conversation(a, b, day_idx=0, news=[])
            a.chat_partner = b.chat_partner = None
        self.assertGreaterEqual(len(sim._poignancy_buffer), 5)
        sim._maybe_request_poignancy()
        self.assertTrue(any(x["job_type"] == "poignancy" for x in llm.seen))


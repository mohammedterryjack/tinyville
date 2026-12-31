"""Unit and multi-day simulation tests for Tinyville."""
import json
import os
import threading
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
        sim = TinyvilleSimulation(DATA_DIR, agent_count=12, llm_client=llm, embedder=emb, seed=7)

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

    def test_default_is_story_cast_of_12(self):
        sim = TinyvilleSimulation(
            DATA_DIR, llm_client=LocalLLMClient(enabled=False),
            embedder=LocalEmbedder("/nonexistent"), seed=1)
        self.assertEqual(sim.agent_count, 12)
        for name in ("Isabella Rodriguez", "Maria Lopez", "Klaus Mueller", "Ayesha Khan", "Hailey Johnson",
                     "Sam Moore", "Jennifer Moore", "Tom Moreno", "Latoya Williams", "John Lin", "Mei Lin", "Eddy Lin"):
            self.assertIn(name, sim.agent_order)
        full = self._sim(25)
        self.assertEqual(full.agent_count, 25)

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
        # News is shared in code, so finish the 2-day run instantly and check diffusion.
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

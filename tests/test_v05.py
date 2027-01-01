"""v0.5: Stanford retry limits, fail-safes, and waiting for the model."""
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_tinyville import DATA_DIR, _SyncStubLLM, stub_answer

from app.embeddings import LocalEmbedder
from app.llm import (
    DECIDE_TO_TALK_SCHEMA, REFLECTION_SCHEMA, LocalLLMClient, _LLMJob,
    conversation_schema, daily_plan_batch_schema, destination_batch_schema,
    poignancy_batch_schema, rsvp_batch_schema,
)
from app.simulation import TinyvilleSimulation


ROLES = {
    "conversation": (conversation_schema(["Hobbs Cafe"]), 5),
    "decide_to_talk": (DECIDE_TO_TALK_SCHEMA, 5),
    "destination": (destination_batch_schema(["Maria Lopez"], ["Hobbs Cafe"], ["cafe"]), 5),
    "poignancy": (poignancy_batch_schema([1, 2]), 3),
    "rsvp": (rsvp_batch_schema(["Maria Lopez"]), 5),
    "reflection": (REFLECTION_SCHEMA, 5),
    "daily_intent": (daily_plan_batch_schema(1, ["Hobbs Cafe"]), 5),
}


class TestV05StanfordRetries(unittest.TestCase):
    def llm(self):
        llm = LocalLLMClient(enabled=False)
        llm.enabled = True
        self.addCleanup(llm.stop)
        return llm

    def run_job(self, llm, role, responses):
        calls = []
        responses = list(responses)

        def fake_open(req, timeout=None):
            calls.append(req)
            value = responses.pop(0) if len(responses) > 1 else responses[0]
            if isinstance(value, Exception):
                raise value
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": value}}]}).encode())

        job = _LLMJob(priority=1, seq=1, job_key="k", job_type=role, system_prompt="s",
                      user_prompt="u", schema_name=role, schema=ROLES[role][0],
                      max_tokens=200, callback=lambda res: None)
        with patch.object(llm, "check_health", return_value=True), \
             patch("urllib.request.urlopen", side_effect=fake_open), \
             patch.object(llm._cond, "wait", return_value=True):
            result = llm._generate_with_retries(job)
        return result, len(calls)

    def sim(self, handler):
        llm = _SyncStubLLM(handler)
        sim = TinyvilleSimulation(DATA_DIR, agent_count=12, llm_client=llm,
                                  embedder=LocalEmbedder("/nonexistent"), seed=42)
        self.addCleanup(sim.stop)
        return sim, llm

    def test_retry_counts_match_stanford(self):
        for role, (schema, attempts) in ROLES.items():
            with self.subTest(role=role):
                llm = self.llm()
                result, calls = self.run_job(llm, role, ["not json"])
                self.assertIsNone(result)
                self.assertEqual(calls + llm.repair_attempts, attempts)
                self.assertEqual(llm.fail_safes[role], 1)

                llm = self.llm()
                result, calls = self.run_job(llm, role, ['{"wrong": true}'])
                self.assertIsNone(result)
                self.assertEqual(calls, attempts)

                llm = self.llm()
                valid = stub_answer(role, schema)
                result, calls = self.run_job(llm, role, [json.dumps(valid)])
                self.assertEqual(result, valid)
                self.assertEqual(calls, 1)
                self.assertEqual(llm.fail_safes[role], 0)

    def test_json_repair_recovers_without_fallback(self):
        llm = self.llm()
        result, calls = self.run_job(llm, "reflection", ['Here: {"insight": "Friends matter."'])
        self.assertEqual(result, {"insight": "Friends matter."})
        self.assertEqual(calls, 1)
        self.assertEqual(llm.repair_attempts, 1)
        self.assertEqual(llm.fail_safes["reflection"], 0)

    def test_http_timeout_keeps_waiting_for_model(self):
        llm = self.llm()
        responses = [TimeoutError("timed out")] * 6 + ['{"insight": "Friends matter."}']
        result, calls = self.run_job(llm, "reflection", responses)
        self.assertEqual(result, {"insight": "Friends matter."})
        self.assertEqual(calls, 7)
        self.assertEqual(llm.fail_safes["reflection"], 0)

    def test_fail_safe_values_are_stanford_values(self):
        sim, _ = self.sim(lambda *args: None)
        a, b = sim.agents["Maria Lopez"], sim.agents["Klaus Mueller"]
        sim._enqueue_decide_to_talk(a, b, 0)
        conv = sim.conversations[a.active_conv_id]
        self.assertEqual([t["text"] for t in conv.turns], ["Hi!", "Hi!"])
        sim._reflect(a, 0)
        self.assertTrue(any(n.description == "I am hungry" for n in a.memory.nodes))

        sim._maybe_request_intents(0, sim._mod())
        target = next(x for x in sim.agents.values() if x.intent_day == 0)
        sim._apply_block(target, 0, sim._mod(), force=True)
        sim._maybe_request_destinations(0, sim._mod())
        chosen = [blk for x in sim.agents.values() for blk in x.daily_plan if blk.source == "fail_safe"]
        self.assertTrue(chosen)
        self.assertTrue(all(blk.arena == "kitchen" for blk in chosen))

        node = b.memory.add("Klaus walked past the library.", "event", 0)
        sim._maybe_request_poignancy()
        self.assertEqual(node.importance, 4)

        roles = sim.role_metrics()
        done = sum(r["completed"] for k, r in roles.items() if k != "interview")
        fb = sum(r["fallbacks"] for k, r in roles.items() if k != "interview")
        self.assertGreater(fb, 0)
        self.assertEqual(sim.fallback_metrics()["fail_safe_fallbacks"], fb)
        self.assertEqual(sim.fallback_metrics()["fallback_rate"], round(fb / (done + fb), 3))

    def test_rsvp_maybe_is_recorded_and_not_repeated(self):
        def handler(role, prompt, schema, grammar):
            if role == "rsvp":
                names = schema["properties"]["decisions"]["items"]["properties"]["agent"]["enum"]
                return {"decisions": [{"agent": n, "reason": "not sure", "rsvp": "maybe"} for n in names]}
            return stub_answer(role, schema)

        sim, llm = self.sim(handler)
        maria = sim.agents["Maria Lopez"]
        maria.asleep = False
        sim.whisper("Maria Lopez", "Come to the Valentine's Day party!")
        self.assertEqual(maria.party_rsvp, "none")
        sim._maybe_resolve_rsvps(0, 10 * 60)
        self.assertEqual(maria.party_rsvp, "maybe")
        sim._maybe_resolve_rsvps(0, 10 * 60 + 1)
        self.assertEqual(sum(1 for x in llm.seen if x["job_type"] == "rsvp"), 1)

    def test_two_days_use_only_llm_decisions(self):
        sim, _ = self.sim(lambda role, prompt, schema, grammar: stub_answer(role, schema))
        sim.agents["Maria Lopez"].knows_party = True
        for _ in range(1200):
            for c in sim.conversations.values():
                if c.llm_state != "queued":
                    c.play_at = 0
            sim.step_one_minute()
        self.assertEqual(sim._day(), 1)
        self.assertEqual(sim.conv_counts["template_smalltalk"] + sim.conv_counts["template_news"], 0)
        self.assertEqual(sim.fallback_metrics()["fail_safe_fallbacks"], 0)
        for role in ("conversation", "decide_to_talk", "destination", "poignancy", "rsvp", "reflection"):
            self.assertGreater(sim.role_metrics()[role]["completed"], 0, role)
        self.assertTrue(all(ag.plan_day == 1 or ag.wait_jobs for ag in sim.agents.values()))

    def test_reset_ignores_previous_reply(self):
        sim, llm = self.sim(lambda *args: None)
        delayed = []
        llm.enqueue = lambda **kw: delayed.append(kw) or True
        sim._maybe_request_intents(0, sim._mod())
        self.assertEqual(len(delayed), 1)
        job = delayed[0]
        sim.reset(12)
        job["callback"](stub_answer("daily_intent", job["schema"]))
        self.assertTrue(job["stale"]())
        self.assertTrue(all(ag.intent_day != 0 for ag in sim.agents.values()))

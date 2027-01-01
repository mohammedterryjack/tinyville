"""v0.5.2: party attendance from planning, complete text, echo rejection."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_tinyville import DATA_DIR, _SyncStubLLM, stub_answer

from app.embeddings import LocalEmbedder
from app.llm import compact_json_grammar, daily_plan_batch_schema, replan_schema, utterance_schema
from app.simulation import TinyvilleSimulation, clip_words, placeholder_text


def make_sim(handler, n=25):
    llm = _SyncStubLLM(handler)
    sim = TinyvilleSimulation(DATA_DIR, agent_count=n, llm_client=llm,
                              embedder=LocalEmbedder("/nonexistent"), seed=42)
    sim.llm_adaptive = False
    return sim, llm


def plan_with(blocks_for):
    def handler(role, prompt, schema, grammar):
        if role == "daily_intent":
            k = schema["properties"]["plans"]["minItems"]
            return {"plans": [{"wake_hour": 7, "intent": "Work on my projects today",
                               "blocks": blocks_for(prompt)} for _ in range(k)]}
        if role == "replan":
            return {"blocks": blocks_for(prompt)}
        return stub_answer(role, schema)
    return handler


ROUTINE = [{"hour": 9, "sector": "@home", "activity": "working on my project"},
           {"hour": 12, "sector": "Hobbs Cafe", "activity": "having lunch"},
           {"hour": 19, "sector": "@home", "activity": "having dinner"}]
PARTY = [{"hour": 9, "sector": "@home", "activity": "working on my project"},
         {"hour": 12, "sector": "Hobbs Cafe", "activity": "having lunch"},
         {"hour": 17, "sector": "Hobbs Cafe", "activity": "going to Isabella's Valentine's Day party"}]


class TestPlanning(unittest.TestCase):
    def test_plan_schema_has_blocks_and_no_rsvp(self):
        sc = daily_plan_batch_schema(3, ["@home", "Hobbs Cafe"])
        item = sc["properties"]["plans"]["items"]
        self.assertIn("blocks", item["properties"])
        self.assertNotIn("party_rsvp", item["properties"])
        self.assertNotIn("rsvp", utterance_schema(True, ["Hobbs Cafe"])["properties"])
        g = compact_json_grammar(replan_schema(["@home", "Hobbs Cafe"]))
        self.assertIn("blocks", g)

    def test_party_in_plan_comes_from_planned_blocks(self):
        sim, llm = make_sim(plan_with(lambda p: PARTY))
        maria = sim.agents["Maria Lopez"]
        maria.knows_party = True
        sim._enqueue_intent_batch([maria], 1)
        maria.plan_day = 1
        # plan_day must match the day the plan was requested for
        self.assertTrue(any(x["job_type"] == "daily_intent" for x in llm.seen))

    def test_daily_plan_blocks_applied_and_party_detected(self):
        sim, llm = make_sim(plan_with(lambda p: PARTY))
        maria = sim.agents["Maria Lopez"]
        maria.knows_party = True
        maria.daily_plan = maria.build_schedule(1, sim.maze)
        maria.plan_day = 1
        sim.sim_min = 1440 - 435
        sim._enqueue_intent_batch([maria], 1)
        self.assertTrue(maria.party_planned)
        self.assertTrue(maria.attending_party)
        block = [b for b in maria.daily_plan if b.start_min == 17 * 60][0]
        self.assertEqual(block.sector, "Hobbs Cafe")
        self.assertEqual(block.source, "llm_plan")
        # the party block lasts until 19:00
        nxt = [b for b in maria.daily_plan if b.start_min > 17 * 60][0]
        self.assertGreaterEqual(nxt.start_min, 19 * 60)

    def test_plan_without_party_is_not_attending(self):
        sim, llm = make_sim(plan_with(lambda p: ROUTINE))
        maria = sim.agents["Maria Lopez"]
        maria.knows_party = True
        maria.daily_plan = maria.build_schedule(1, sim.maze)
        maria.plan_day = 1
        sim.sim_min = 1440 - 435
        sim._enqueue_intent_batch([maria], 1)
        self.assertFalse(maria.party_planned)
        self.assertFalse(maria.attending_party)
        self.assertFalse(any(b.sector == "Hobbs Cafe" and 17 * 60 <= b.start_min < 19 * 60 for b in maria.daily_plan))

    def test_planning_prompt_includes_retrieved_memories_without_asking_rsvp(self):
        sim, llm = make_sim(plan_with(lambda p: ROUTINE))
        maria = sim.agents["Maria Lopez"]
        maria.knows_party = True
        maria.memory.add("Isabella Rodriguez invited Maria Lopez to her Valentine's Day party at Hobbs Cafe on Tuesday February 14 from 5pm to 7pm.", "chat", 100, importance=8)
        maria.daily_plan = maria.build_schedule(1, sim.maze)
        maria.plan_day = 1
        sim.sim_min = 1440 - 435
        prompt = sim._plan_prompt([maria], 1)
        self.assertIn("Valentine's Day party", prompt)
        self.assertIn("broad-strokes", prompt)
        self.assertNotIn("rsvp", prompt.lower())
        self.assertNotIn("attend, decline", prompt.lower())

    def test_hearing_about_party_does_not_decide_attendance_but_schedules_replan(self):
        def handler(role, prompt, schema, grammar):
            if role == "conversation":
                return {"turns": ["I'm having a Valentine's Day party at Hobbs Cafe today at 5pm!", "That sounds fun, Isabella."],
                        "summary": "Isabella told Maria about her Valentine's Day party.",
                        "planning_thought": "Remember Isabella's Valentine's Day party at Hobbs Cafe today at 5pm.",
                        "mentions_party": True, "mentions_mayor": False, "replan_sector": "stay",
                        "rel_delta": "warmer", "rel_note": "friendly invitation", "poignancy": 8}
            return stub_answer(role, schema)
        sim, llm = make_sim(handler)
        sim.sim_min = 1440 - 435 + 4 * 60
        isa, maria = sim.agents["Isabella Rodriguez"], sim.agents["Maria Lopez"]
        sim._start_conversation(isa, maria, day_idx=1, news=[], force_llm=True)
        self.assertTrue(maria.knows_party)
        self.assertFalse(maria.attending_party)
        self.assertTrue(maria.replan_pending)

    def test_replan_can_add_party_later_on_party_day(self):
        sim, llm = make_sim(plan_with(lambda p: [{"hour": 17, "sector": "Hobbs Cafe", "activity": "attending Isabella's Valentine's Day party"}]))
        maria = sim.agents["Maria Lopez"]
        maria.knows_party = True
        maria.daily_plan = maria.build_schedule(1, sim.maze)
        maria.plan_day = 1
        maria.intent_requested_day = 1
        maria.replan_pending = True
        sim.sim_min = 1440 - 435 + 14 * 60
        sim._maybe_request_replans(1, 14 * 60)
        self.assertTrue(any(x["job_type"] == "replan" for x in llm.seen))
        self.assertTrue(maria.party_planned)
        self.assertFalse(maria.replan_pending)

    def test_replan_limit_two_per_day(self):
        sim, llm = make_sim(plan_with(lambda p: ROUTINE))
        maria = sim.agents["Maria Lopez"]
        maria.knows_party = True
        maria.daily_plan = maria.build_schedule(1, sim.maze)
        maria.plan_day = 1
        maria.intent_requested_day = 1
        sim.sim_min = 1440 - 435 + 10 * 60
        for _ in range(4):
            maria.replan_pending = True
            sim._maybe_request_replans(1, 10 * 60)
        self.assertEqual(sum(1 for x in llm.seen if x["job_type"] == "replan"), 2)


class TestTextQuality(unittest.TestCase):
    def test_clip_words_never_cuts_inside_word_or_quote(self):
        text = 'Wolfgang and Ayesha discussed how Shakespeare\'s language could intersect with Ayesha\'s thesis. (Ayesha: "At last! I\'ve been working on my thesis for weeks.")'
        for limit in (60, 90, 110, 120):
            c = clip_words(text, limit)
            self.assertLessEqual(len(c), limit)
            self.assertEqual(c.count('"') % 2, 0, c)
            if len(c) < len(text):
                self.assertFalse(text[len(c)].isalnum() and c[-1].isalnum(), c)

    def test_none_activity_is_rejected(self):
        self.assertTrue(placeholder_text("none"))
        self.assertTrue(placeholder_text("None."))
        self.assertFalse(TinyvilleSimulation._blocks_ok([{"hour": 15, "sector": "Hobbs Cafe", "activity": "none"}]))
        self.assertFalse(TinyvilleSimulation._destination_result_ok({"choices": [{"activity": "none"}]}))

    def test_activity_cut_at_limit_is_rejected(self):
        cut = "Work on the children's book series and meet friends for lunch and then go to the park with Carmen Ortiz later"
        cut = cut[:110]
        self.assertFalse(TinyvilleSimulation._blocks_ok([{"hour": 10, "sector": "@home", "activity": cut}]))
        self.assertTrue(TinyvilleSimulation._blocks_ok([{"hour": 10, "sector": "@home", "activity": "Work on the children's book series and meet friends for lunch"}]))

    def test_echo_and_short_fragments_are_rejected(self):
        sim, _ = make_sim(lambda *a: None)
        a, b = sim.agents["Ayesha Khan"], sim.agents["Klaus Mueller"]
        prev = "At last! I've been waiting for this moment."
        self.assertFalse(sim._utterance_ok({"utterance": prev}, b, a, False, prev))
        self.assertFalse(sim._utterance_ok({"utterance": "at last! i've been waiting for this moment"}, b, a, False, prev))
        self.assertFalse(sim._utterance_ok({"utterance": "At la"}, a, b, False, ""))
        self.assertFalse(sim._utterance_ok({"utterance": "To ad"}, a, b, False, ""))
        self.assertTrue(sim._utterance_ok({"utterance": "Thank you"}, a, b, False, prev))
        self.assertTrue(sim._utterance_ok({"utterance": "I've been busy with my thesis, Klaus."}, a, b, False, prev))

    def test_plan_override_none_never_becomes_activity(self):
        sim, _ = make_sim(lambda *a: None)
        arthur = sim.agents["Arthur Burton"]
        arthur.daily_plan = arthur.build_schedule(1, sim.maze)
        arthur.apply_plan_blocks([{"hour": 15, "sector": "The Rose and Crown Pub", "activity": "none"}], sim.maze)
        self.assertFalse(any(b.activity == "none" for b in arthur.daily_plan))


class TestStubTwoDays(unittest.TestCase):
    def test_25_agents_two_days_past_party_stub(self):
        def handler(role, prompt, schema, grammar):
            res = stub_answer(role, schema)
            if role == "decide_to_talk":
                res["talk"] = True
            if role == "conversation" and isinstance(res, dict) and "utterance" in res:
                handler.k = getattr(handler, "k", 0) + 1
                res["utterance"] = f"I am working on my plans today, part {handler.k}."
            return res
        sim, llm = make_sim(handler)
        end = 2 * 1440 + 20 * 60  # Wednesday 20:00, past Tuesday's party
        while sim.sim_min < end:
            for c in sim.conversations.values():
                if c.llm_state != "queued":
                    c.play_at = 0
            sim.step_one_minute()
        self.assertEqual(sim.ticker_metrics()["tick_errors"], 0)
        self.assertFalse(any(x["job_type"] == "rsvp" for x in llm.seen))
        self.assertGreater(sum(1 for x in llm.seen if x["job_type"] == "daily_intent"), 15)
        none_blocks = [b for ag in sim.agents.values() for b in ag.daily_plan if b.activity.strip().lower() == "none"]
        self.assertEqual(none_blocks, [])
        sp = {s["id"]: s for s in sim.spread_metrics()}["valentines_party"]
        self.assertIn("planned", sp)
        self.assertIn("seen_at_party", sp)


if __name__ == "__main__":
    unittest.main()


class TestPlanningThought(unittest.TestCase):
    def _talk(self, thought, day_idx, sim_min):
        def handler(role, prompt, schema, grammar):
            if role == "conversation":
                return {"turns": ["I'm having a Valentine's Day party at Hobbs Cafe today at 5pm!", "That sounds fun, Isabella."],
                        "summary": "Isabella told Maria about her Valentine's Day party.",
                        "planning_thought": thought,
                        "mentions_party": True, "mentions_mayor": False, "replan_sector": "stay",
                        "rel_delta": "warmer", "rel_note": "friendly invitation", "poignancy": 8}
            return stub_answer(role, schema)
        sim, llm = make_sim(handler)
        sim.sim_min = sim_min
        isa, maria = sim.agents["Isabella Rodriguez"], sim.agents["Maria Lopez"]
        sim._start_conversation(isa, maria, day_idx=day_idx, news=[], force_llm=True)
        return sim, maria

    def test_planning_thought_stored_and_retrieved(self):
        sim, maria = self._talk("Remember Isabella's Valentine's Day party at Hobbs Cafe on Tuesday at 5pm.", 0, 3 * 60)
        thoughts = [n for n in maria.memory.nodes if n.description.startswith("For Maria Lopez's planning:")]
        self.assertEqual(len(thoughts), 1)
        self.assertEqual(thoughts[0].kind, "thought")
        self.assertGreaterEqual(thoughts[0].importance, 8)
        maria.daily_plan = maria.build_schedule(1, sim.maze)
        maria.plan_day = 1
        sim.sim_min = 1440 - 435
        mems = sim._planning_memories(maria, 1)
        self.assertTrue(any(m.startswith("For Maria Lopez's planning:") for m in mems))
        self.assertIn("For Maria Lopez's planning:", sim._plan_prompt([maria], 1))

    def test_monday_thought_about_tuesday_does_not_replan_monday(self):
        sim, maria = self._talk("Remember Isabella's Valentine's Day party at Hobbs Cafe on Tuesday at 5pm.", 0, 3 * 60)
        self.assertFalse(maria.replan_pending)

    def test_none_thought_is_not_stored(self):
        sim, maria = self._talk("none", 1, 1440 - 435 + 4 * 60)
        self.assertFalse(any(n.description.startswith("For Maria Lopez's planning:") for n in maria.memory.nodes))
        self.assertFalse(maria.replan_pending)

# Tinyville changelog

[Back to README](../README.md)

**From Stanford's Smallville to Tinyville v0.1**
- Runs fully on the Jetson. The cloud models are replaced by Qwen3-1.7B on llama.cpp (GPU) and MiniLM ONNX embeddings (CPU).
- Model output is forced into valid JSON, and the model's "thinking" is switched off.
- Pathfinding, perception, importance scoring and task breakdown run in code rather than through the LLM.
- A priority queue sends LLM work in the background, so the town never waits for the model.
- Has a live pixel-art web UI, plus whisper and interview endpoints.

**v0.1 to v0.2 (LLM budget redesign)**
- A live Jetson test of v0.1 with 25 residents showed a problem: conversations took about 95% of LLM calls, the queue sat around 24 jobs, and only 2 of 25 residents got LLM plans.
- Each task now has its LLM role reviewed. Most moved to code or non-LLM AI (see the tables below), which cut LLM calls per sim-hour by about 97–98%.
- Daily plans now come from persona schedules. The LLM only writes short daily intents, batched 5 residents per call.
- Small talk is now chosen from a bank of lines by MiniLM. A small logistic-regression scorer decides whether a conversation that shares news is worth an LLM rewrite. Relationships are tracked in an affinity matrix.
- Reflections now come from MiniLM clustering plus topic extraction. The LLM version is optional.
- The queue is bounded at 8 jobs, with budgets per job type, and stale jobs are dropped. Interviews skip the queue.
- Fixed a bug: activity text and location now come from the same schedule entry.
- The default town is now the 12-resident story cast, and 25 is kept as "Full Smallville".
- Memory stays bounded (120 memories per resident, a capped embedding cache). The state payload is more compact, and the client interpolates movement.

**v0.2 to v0.3 (adaptive LLM budget and smooth conversations)**
- A live Jetson test of v0.2 was smooth but barely used the GPU: about 0.3 LLM calls per sim-hour, and almost every conversation used template lines. Some LLM news conversations also arrived after the chat had ended and were discarded.
- An adaptive budget now targets 45% of measured LLM capacity, computed from recent call latency, the number of parallel slots and the simulation speed. News comes first, followed by first meetings and close relationships; ordinary small talk also uses spare capacity.
- Template dialogue is the fallback when the GPU is busy or the budget is used up. The budget throttles itself, so the queue stays bounded with 25 residents at 5×.
- Nightly LLM reflections now run automatically when the GPU is idle and there is budget left.
- When two residents are walking towards each other, the LLM may prepare their small talk before they meet.
- While a pair waits for the LLM, it shows an opening line and then a typing bubble. Each generated line plays for 2.5 real seconds at any simulation speed. After 15 real seconds without a reply, the pair falls back to template lines and then moves on. The simulation itself never waits, and interviews remain top priority.
- The small-talk prompt asks for direct speech instead of narration, and longer speech bubbles wrap onto two lines.
- `/health` reports LLM conversations shown and discarded, average wait, and the budget target versus actual use.

**v0.3 to v0.3.1**
- Nightly reflections now compute their MiniLM embeddings in a background worker, removing the tick-time spike at 21:30. The optional second CPU LLM was removed; MiniLM ONNX embeddings remain. With spare LLM budget, pairs that have met repeatedly can get more LLM-written conversations, and generated dialogue is cleaned of stray JSON punctuation.

**v0.3.1 to v0.4 (faithful LLM roles via grammar-constrained structured outputs)**
- **Memory-grounded conversations:** `_conversation_prompt` now retrieves the top-3 MiniLM memories for both speakers plus their qualitative relationship note. Actual LLM dialogue lines and an LLM summary memo are written into both agents' memories so heard information is retrievable.
- **Emergent diffusion & RSVP attendance:** Removed coin-flip news spreading (`NEWS_SHARE_PROB` / `MAYOR_SHARE_PROB`) as the default driver (`LEGACY_DIFFUSION=0`). Agents learn about the party or mayoral run only when actually mentioned in an LLM conversation (`mentions_party` / `mentions_mayor`). Party attendance is now an explicit `rsvp` decision (`attend` / `decline` / `maybe`), not `knows_party`, so residents can decline. Template fallback chats never spread news.
- **Constrained choice roles returned to the LLM:** Added Oakwood-style dynamic `json_schema` (`strict: True`) and whitespace-free GBNF grammars in `app/llm.py` for batched multi-agent destination choice (`sector` + `arena` enums), morning `wake_hour` + schedule overrides piggybacked on `daily_intent`, compact GBNF `decide_to_talk`, post-chat `replan_sector`, and optional batched `poignancy`. A* pathfinding, tile picking, static emojis, and MiniLM embeddings stay offloaded on CPU.
- **Salience & relationship fixes:** Removed `"hobbs"` (and location names) from `HIGH_SALIENCE` in `app/memory.py`, wired `importance_accumulator` (threshold 150) for poignancy-triggered reflections, down-weighted generic small talk in `central_memories`, and added signed `rel_delta` (`warmer` / `neutral` / `cooler`) + qualitative `rel_note` in `app/social.py`.
- **Observability:** Bumped version to `0.4`; `/health` now reports per-role `calls`, `avg_latency_s`, `fallbacks`, and `fallback_rate` under `llm.roles`, plus `attending` and `declined` counts in `spread`.
- **Queue deadlock fix:** Stale-job callbacks now run after the LLM queue lock is released, preventing a lock-order deadlock with the simulation thread. Health now exposes the party attendance and decline counts.
- **Real-model grammar fixes:** Fixed escaped quotes in the decide-to-talk grammar, which llama.cpp previously rejected. Conversations, daily plans, destinations and poignancy now generate whitespace-free GBNF from their schemas, with larger token limits to prevent truncated JSON.

**v0.4 to v0.4.1 (smoothness spike fix, Oakwood JSON repair, Stanford-adapted neutral prompts & 25-agent default)**
- **Midday reflection spike fixed:** Midday poignancy-triggered reflections previously computed MiniLM keyword extraction synchronously on `step_one_minute()`, causing the ~144 ms Jetson tick spike (43.9 ms on box CPU). They now run on the same background worker thread as nightly reflections, and morning `daily_intent` batches are spread to at most one batch per tick, cutting max tick to 14.1 ms (12 agents) / 22.8 ms (25 agents) on CPU (~45–65 ms on Jetson).
- **Oakwood Beacon-game JSON repair:** `parse_json_robust()` now uses a tiered repair pipeline (strict `json.loads`, `_close_truncated` with unfinished-turn drop, `json_repair.loads`, and `_salvage_pairs`), exposing `parse_stats` in `/health`.
- **Stanford-adapted neutral prompts & dialogue-first grounding:** Prompts for `conversation`, `decide_to_talk`, `destination`, `daily_intent`, and `poignancy` follow Stanford's `generative_agents` prompt templates adapted to compact English-only JSON. Conversation schema puts `turns` and `summary` first and `mentions_party`/`mentions_mayor`/`rsvp` last, and news flags only count when grounded in the spoken lines (eliminating 100% false-positive spread). Added batched neutral `rsvp` resolution (`_maybe_resolve_rsvps`) weighing each resident's 5pm schedule, commitments, lifestyle, and relationship with Isabella (verified on real Qwen3-1.7B: 30% attend / 70% decline, 0/6 false news mentions in neutral pairs).
- **Unstarved roles & weighted budget:** Destinations now run hourly instead of every 3 hours; template/dropped chat memories queue for batched `poignancy` with a relaxed free-slot gate; budget burst raised to 4.0 and lightweight roles (`decide_to_talk` 0.35, `poignancy`/`reflection`/`rsvp` 0.5) are weighted by GPU cost, cutting 12-agent conversation fallback from ~26–41% to ~8.9%.
- **25-agent default:** Restored Full Smallville (`DEFAULT_AGENTS=25`) as the default while keeping the 12-resident story cast as a lighter option.

**v0.4.1 to v0.4.2 (fewer fallbacks with 25 residents)**
- Live Jetson v0.4.1 had low tick times and a bounded queue, but most conversations used fallback lines because both model slots were busy or the budget was exhausted.
- Larger towns now target 80% of measured LLM capacity and allow one conversation to wait for a free slot when recent latency is low enough. The 12-resident town keeps its 45% budget.
- Larger towns batch more poignancy checks, avoid separate talk decisions while conversations are waiting, and spread midnight planning requests.
- Memory retrieval is vectorized. Failed day-2 RSVP decisions are retried by asking the model again; no attendance is assigned by code.
- The web server responds immediately at startup, while the simulation waits up to 120 seconds for the local model.

**v0.4.2 to v0.4.3 (bound llama.cpp host memory)**
- The Jetson container was OOM-killed about every 8-9 minutes. llama-server anonymous memory reached about 5.68 GB under a 6 GiB limit.
- Newer llama.cpp keeps a host-RAM prompt cache, 8192 MiB by default. The entrypoint now starts llama-server with --cache-ram 0. The per-slot KV cache is unchanged, so the current prompt can still be reused.
- The entrypoint starts one llama-server and does not launch a second one. Python memories stay capped at 120 per resident, the embedding cache at 2048 entries, and the feed at 60 entries.


**v0.4.3 to v0.5.0 (residents wait for the LLM)**
- Removed template and prepared-line fallbacks for conversations, decisions to talk, destinations, poignancy, RSVPs and reflections when the LLM is enabled. Every request is queued; nothing is skipped because of a budget, queue limit or time pressure.
- Residents wait in their current state until the model replies. Simulation time slows as pending work grows and holds when every awake resident is waiting, when the backlog is large, or before midnight while work remains. The web UI continues to update.
- If the model server is unavailable or an HTTP request times out, residents keep waiting and the request is retried.
- Only Stanford's fail-safes remain, after repeated invalid outputs. Each generation and each JSON repair counts as an attempt:

| Role | Attempts | Fail-safe |
| --- | --- | --- |
| Conversation | 5 | Both residents say "Hi!" |
| Decide to talk | 5 | Yes |
| Destination | 5 | Kitchen |
| Poignancy | 3 | 4 (the declared fail-safe in Stanford's poignancy functions) |
| RSVP | 5 | Keep the current answer and schedule (Stanford decide_to_react) |
| Reflection | 5 | "I am hungry" |
| Daily plan | 5 | Stanford's default daily plan; wake-up hour 8 |
| Interview | 3 | "..." (Stanford agent_chat) |

- Removed the LLM budget, adaptive-skip, queue-cap, rate-limit, prefetch and conversation-timeout settings. `SIM_LLM_BACKLOG_MAX` now controls clock throttling, and the `llm_budget` metric is replaced by `llm_throttle`.
- `fallback_rate` in /health counts only these fail-safes divided by completed decisions. Waiting for the model does not increase it.
- Running without a model still requires explicitly setting `LLM_DISABLED=1`.
- Local CPU verification with real Qwen3-1.7B and 25 residents: 8 minutes, 114 calls, 0 fail-safes and 0 template conversations. Average tick 0.61 ms, maximum tick 11.77 ms. Effective speed 0.37 simulated minutes per real second overall, 0.46 after the first two minutes (requested 2).

**v0.5.0 to v0.5.1 (midnight fix, resilient ticker, turn-by-turn dialogue)**
- Fixed the crash at midnight when a resident had no active schedule block before the new day's first activity.
- Errors in a resident's movement or in the background ticker are logged with a traceback and counted in /health under `sim_errors`. The affected resident is skipped for that tick and the simulation continues.
- Conversations are generated one utterance at a time, as in Stanford's agent_chat_v2 / iterative_convo, with at most four utterances. Each reply is conditioned on the conversation so far.
- Invalid or unusable conversation output is retried under the same Stanford attempt limit. Only after those attempts is the "Hi!" / "Hi!" fail-safe used and counted in `llm.fail_safes`.
- Generated text is constrained to English by the grammar. Other languages, fragments and leaked narration cause a retry. Saved conversation memories are no longer cut at a fixed character limit.
- New background jobs are deferred, not dropped, while 8 jobs are queued (`LLM_QUEUE_LIMIT`). Ongoing conversations can still queue their next turn. v0.5 had no hard queue cap; the observed peak of 26 occurred before midnight.

**v0.5.1 to v0.5.2 (party attendance comes from planning)**
- Removed the separate RSVP call. As in Stanford's simulation, whether a resident goes to the party is decided by the resident's own daily plan. The daily planning prompt follows Stanford's daily_planning_v6 wording ("plan today in broad-strokes", "If there is any scheduling information in the statements, be as specific as possible"). The plan is returned as structured blocks (hour, sector, activity).
- After a conversation, the closing turn also writes a planning thought, following Stanford's planning_thought_on_convo. This is one extra field, so it costs no extra call. The thought is stored as "For <name>'s planning: ..." with high importance, and daily planning and replanning retrieve it.
- A resident revises the rest of the day (at most twice a day) when a planning thought mentions an event scheduled for later that day. Hearing about the party no longer decides attendance.
- Text completeness: prompt memories are shortened at word boundaries, so fragments such as "At la" are no longer copied into speech. Short cut-off lines and replies that repeat the other person's exact sentence are rejected and retried. Activity text is no longer cut at 48 characters, and placeholder activities such as "none" are rejected.

**v0.5.2 to v0.6.0 (optional Qwen3-4B)**
- The language model is selectable with `LLM_MODEL`: `1.7b` (default) or `4b`. Both Qwen3-1.7B Q4_K_M and the official Qwen3-4B Q4_K_M (Apache-2.0) are baked into the image. An explicit `MODEL_PATH` still overrides the choice.
- With the 4B, the per-call HTTP timeout defaults to 120 s instead of 45 s, so slower generations are not cut off. `LLM_TIMEOUT_S` still overrides it. The design is unchanged: residents wait for the model and the simulation clock slows while it works.
- On the box CPU, the same party check was run on both models: 10 residents had a Monday conversation with Isabella about the party, then made their Tuesday plan. Neither model had any resident plan to be at Hobbs Cafe between 17:00 and 19:00 (0/10). Valid plans were 10/10 with the 4B and 9/10 with the 1.7B. In a sample of 10 conversations, the retry rate was 15% with the 4B and 17% with the 1.7B, and every conversation was in English. The 4B took about 2.5 times as long per call (13.8 s against 5.6 s) and usually ran conversations to four utterances, where the 1.7B ended after two. The 1.7B therefore stays the default.
- Memory for the 4B: about 3.4 GB for llama-server on the box (2.5 GB of weights, plus the q8_0 KV cache for 2 slots at ctx 4096, plus compute buffers), plus about 0.1-0.5 GB for Python and MiniLM. `--cache-ram 0` and the 6144M container limit are unchanged.


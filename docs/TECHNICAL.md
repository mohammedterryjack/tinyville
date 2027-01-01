# Tinyville technical details

[Back to README](../README.md)

## Current LLM budget

Capacity per sim-hour = parallel slots ÷ recent latency per conversation call × 60 ÷ simulation speed. The target is `LLM_BUDGET_FRACTION` (default 0.80 for more than 12 residents, 0.45 otherwise) of that capacity. A token bucket admits conversations, pre-fetches and nightly reflections; daily-intent calls on the same GPU also consume budget. With 25 residents, one conversation may wait when both slots are busy, if the model is answering quickly enough; otherwise residents use template dialogue when there is no room.

With the Jetson's v0.2 measurement of 2.2 s per call and 2 slots:

| Speed | Capacity (calls per sim-hour) | Target at 45% |
| --- | --- | --- |
| 2× (default) | ~27 | ~12 |
| 5× | ~11 | ~4.9 |

The target is the same for 12 and 25 residents. Twelve residents meet less often, so at 2× they may use less than the target; 25 residents usually come closer to it.

Queue rules: priority is interview > daily intent > news conversation > reflection. The queue holds at most 8 jobs, each type has its own cap, stale jobs are dropped (a chat whose pair walked apart, or an intent for a past day), and per-type rate limits apply. `/health` reports calls by type, dropped counts by reason, queue depth, the share of agents with a fresh plan, template vs LLM conversation counts, LLM conversations shown and discarded, average wait, and the budget target versus actual use.

## Local models

- **Model:** `Qwen3-1.7B-Q4_K_M.gguf` (1.11 GB, Apache-2.0) on `llama.cpp` CUDA (`b13584`, SM 8.7, Flash Attention + Q8_0 KV cache, thinking off, JSON-schema constrained output, shared prompt prefix for cache reuse).
- **Slots:** `-np 2` by default (`LLAMA_PARALLEL`), context 4096 (`LLM_CTX`).
- **Embeddings:** `all-MiniLM-L6-v2` int8 ONNX (22 MB) on the CPU.

## Town size
- **Default: 25 residents** (`DEFAULT_AGENTS=25`). **Lighter story cast: 12 residents** (`DEFAULT_AGENTS=12`):
  - Valentine's party: Isabella Rodriguez, Maria Lopez, Klaus Mueller, Ayesha Khan, Hailey Johnson.
  - Sam's mayoral run: Sam Moore, Jennifer Moore, Tom Moreno, Latoya Williams, John Lin, Mei Lin, Eddy Lin.
- Switch between the **25** and **12** buttons in the UI.
- The paper gives no reason for choosing 25 agents. Its diffusion results are percentages: the party reached 13 of 25 (52%) and Sam's mayoral run reached 8 of 25 (32%).

## Information diffusion (2 sim-days, LLM off, average over 7 seeds)
| Town | Valentine's party | Sam's mayoral run |
| --- | --- | --- |
| 12 residents (story cast) | 51% | 48% |
| 25 residents (Full Smallville) | 71% | 46% |
| Paper (25 agents) | 52% | 32% |

Before tuning, news was always passed on and both stories reached 100%.

## Performance on a development PC (CPU)
- Nightfall at 21:30: before v0.3.1 that single tick took 114 ms with 12 residents and 175 ms with 25. With background reflections it took under 2 ms for both.
- Sim tick: 0.20 ms per sim-minute at 12 residents, 0.68 ms at 25.
- Process CPU while the sim runs: about 2% of one core with the background ticker.
- Memory after 2 sim-days: ~108 MB at both 12 and 25 residents, and ~113 MB after 7 sim-days at 25 (Python process only, excluding llama.cpp).
- The browser gets compact state (`/api/state?compact=1`) and interpolates sprite movement between updates. Speech bubbles show an opening line instantly, and LLM lines appear when the reply is ready.

## Comparison with Stanford's Smallville

> The per-task costs in this table are earlier estimates, based in part on an observed average of 6.2 seconds per GPU call. Current live measurements are in the [README](../README.md#performance).

| Task | Original Stanford code | Tinyville now | Where it runs | Rough cost per call |
| --- | --- | --- | --- | --- |
| Perception (what is nearby) | Code: scans tiles within the agent's vision radius and stores nearby events | Code: map-tile lookup for the current place; compares residents every 3 sim-minutes to find encounters. Does not store every observed event | Code, CPU | < 0.1 ms |
| Pathfinding and movement | Code: path finder over the map | Code: cached A*; finds a new route if a chat interrupted the old one; moves up to 3 tiles per sim-minute | Code, CPU | ~2 ms new route, ~0.001 ms cached |
| Choosing a location, room or object | LLM prompts choose the sector, then the room, then the object | Code: the schedule names the place; `Maze.pick_tile` picks a reachable tile. Does not separately choose an object for each action | Code, CPU | < 0.1 ms |
| Wake-up and bed time | LLM prompt | Code: fixed times in each resident's schedule | Code, CPU | < 0.1 ms |
| Daily plan | LLM prompt writes a broad daily plan | Code: persona-specific schedule templates (`SCHEDULES`) | Code, CPU | < 0.1 ms |
| Daily status and intent | LLM prompts rewrite the resident's status from recent memories | GPU LLM writes one short intent per resident, batched 5 per call. | GPU LLM | ~6–10 s per batch |
| Hourly plan | LLM prompt expands the day into an hourly schedule | Code: selects the schedule block whose start time has passed | Code, CPU | < 0.1 ms |
| Task decomposition | LLM prompts split each activity into smaller tasks | Code: each schedule block is already the activity; no separate fine-grained decomposition | Code, CPU | < 0.1 ms |
| Inserting new activities (party attendance) | LLM prompt revises the remaining schedule | Code: inserts the Tuesday 17:00–19:00 party for residents who heard about it | Code, CPU | < 0.1 ms |
| Emoji and action description | LLM prompts generate an emoji and action description | Code: emoji and text come from the schedule; while walking, the label says where the resident is going | Code, CPU | < 0.01 ms |
| Updating objects and object state | LLM prompts describe changes to objects | Not simulated; objects do not change state | — | — |
| Embeddings | OpenAI embedding API | Local all-MiniLM-L6-v2 int8 ONNX, with a cache of at most 2048 entries | Non-LLM AI, CPU | ~2 ms uncached, near 0 cached |
| Importance scoring | LLM prompt scores each memory | Code: keyword and novelty heuristic (`score_importance`) | Code, CPU | < 0.1 ms |
| Memory keywords and event triples | LLM prompts extract subject, action and object keywords | Code: simple keyword extraction | Code, CPU | < 0.1 ms |
| Memory retrieval | Code ranks memories by recency, importance and embedding relevance | Code ranks by the same three factors using MiniLM embeddings | Code + non-LLM AI, CPU | < 1 ms |
| Forgetting old memories | Memories carry expiration times | Code: keeps up to 120 memories per resident, preferring story memories and reflections | Code, CPU | < 0.1 ms |
| Reaction decisions / deciding to talk | LLM prompts decide whether to react or start a conversation | Code: nearby awake residents talk unless the pair talked within 50 sim-minutes; passing residents stop 35% of the time if there is no news. After a chat, residents resume their route | Code, CPU | < 0.1 ms |
| Relationships | LLM prompts summarize the relationship between two residents | Code: affinity matrix seeded from initial memories and increased after each chat | Code, CPU | < 0.01 ms |
| Escalate decision (use the LLM for this chat?) | None; conversations used the LLM | Adaptive budget based on live latency and simulation speed. Priority: news, first meetings, close relationships, then other small talk | Non-LLM AI, CPU | < 0.01 ms |
| Small talk | LLM prompt writes the dialogue | GPU LLM writes two lines when it has spare capacity. Otherwise MiniLM retrieves matching lines from a line bank by relationship, time and place; code fills in names and activities | GPU LLM when there is budget; otherwise non-LLM AI, CPU | ~2 s for LLM; ~1–10 ms for fallback |
| Spreading news | LLM dialogue; listeners store what they heard | Code: each topic is shared with probability 0.06 for the party and 0.02 for the election (2.2× when Isabella or Sam is telling it). News is stored immediately | Code, CPU | < 0.1 ms |
| News conversation wording | LLM prompt writes the dialogue | Code shows an opening line, then a typing bubble; the pair waits up to 15 real seconds for the GPU LLM and then plays its lines, or falls back to template lines | GPU LLM, with code fallback | ~6–8 s |
| Conversation summary and memory | LLM prompts summarize the conversation into memories and thoughts | Code: stores a short template summary for both residents | Code, CPU | < 0.1 ms |
| Reflection trigger | Code: triggers when accumulated importance is high | Code: runs once per resident after 21:30 | Code, CPU | < 0.01 ms |
| Reflections | LLM prompts generate questions, insights and evidence | MiniLM finds the most representative memories of the day and extracts key topics. Additional nightly LLM insight when the GPU has headroom (`LLM_REFLECTIONS=auto`, default) | Non-LLM AI, background CPU worker; optional insight on GPU LLM | ~10–30 ms; ~5–6 s for optional LLM insight |
| Player interview | LLM prompt with the persona and memories | GPU LLM answers using the four most relevant memories; submitted directly without waiting in the background queue | GPU LLM | ~3–6 s |
| Player whisper | LLM prompt turns the whisper into an inner thought | Code: stores the whisper directly as an important memory and updates known news | Code, CPU | < 0.1 ms |

## Tasks taken off the LLM
Tinyville no longer asks an LLM to write daily or hourly plans, decompose tasks, choose locations, score or store memories, decide whether to react, summarize conversations or relationships, or produce default reflections. Resident schedules are now more predictable and less varied than the original's, and small talk repeats more often. Since v0.3 the main LLM writes news conversations, as much small talk as the budget allows, nightly reflections when there is spare GPU time, and interviews.

## Historical LLM call benchmark: v0.1 to v0.2

These figures count the requests each version generated over 24 sim-hours with an instant stub and the same seed (42), before queue limits discarded any. The previous Tinyville used for "before" is commit 31e1f67. Calls are per sim-hour.

| Previous Tinyville role | Share before (25 agents) | Before: 12 agents | After: 12 agents | Before: 25 agents | After: 25 agents | Replacement | Quality lost | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Daily planning | 5.2% | 0.75 | 0.25 (batched intents) | 1.50 | 0.42 (batched intents) | Persona schedule templates, plus one short LLM intent per resident | Less day-to-day variation | Mostly offloaded |
| Conversations, including small talk | 88.6% | 8.25 | 0.08 | 25.33 | 0.17 | MiniLM line bank, template news lines, affinity matrix and escalation scorer | Small talk is less original; some news still gets LLM dialogue | Mostly offloaded |
| Reflections | 6.1% | 0.71 | 0 | 1.75 | 0 | MiniLM central memories and keyword extraction | Less personal, written insight | Offloaded; LLM optional |
| Interviews | Player-driven | On demand | On demand | On demand | On demand | None | None | Kept on GPU LLM |
| Escalate decision | Not a separate LLM role | 0 | 0 | 0 | 0 | Logistic-regression scorer | None compared with before | No LLM |
| **Total** | **100%** | **9.71** | **0.33** | **28.58** | **0.58** | | | **96.6% fewer (12), 98.0% fewer (25)** |

The live Jetson run of v0.1 completed 68 calls in about 8 sim-hours with 25 agents at speed 2 (8.5 per sim-hour), including 65 conversations, and its queue stayed near 24. That completed rate was limited by the GPU; v0.1 generated more requests than it could serve.

## Historical budget (v0.2)

> These figures describe v0.2. Since v0.3, pairs wait up to 15 real seconds for an LLM reply and then fall back to prepared lines.

The Jetson GPU answers about one call every 6 s per slot. With 2 slots (`-np 2`) that is about 20 calls per real minute.

| Speed | Real seconds per sim-hour | Calls available per sim-hour |
| --- | --- | --- |
| 1× | 60 | ~20 |
| 2× (default) | 30 | ~10 |
| 5× | 12 | ~4 |

Demand after the redesign (instant stub, 24 sim-hours, same measurement as the table above):

| Town | Intent batches per sim-day | News chats sent to the LLM per sim-day | Calls per sim-hour | Utilization at 5× (4 calls per sim-hour) |
| --- | --- | --- | --- | --- |
| 12 residents | 3 | ~2 | 0.33 | ~8% |
| 25 residents | 5 | ~4 | 0.58 | ~15% |

A news conversation lasts 12 sim-minutes (12 s at 1×, 6 s at 2×, 2.4 s at 5×). If the LLM reply arrives after the conversation ends, it is discarded and the template dialogue remains; the news itself still spreads.

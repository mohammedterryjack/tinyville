# Tinyville

Stanford's **Generative Agents (Smallville)** (Park et al., UIST '23, [arXiv 2304.03442](https://arxiv.org/abs/2304.03442)) adapted to run **100% locally on an NVIDIA Jetson Orin Nano (8 GB, 15W)** with no cloud APIs.

## Summary of changes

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
- An optional second small LLM can run on the CPU (`CPU_LLM=on`, Qwen3-0.6B). It is off by default.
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

## Town size
- **Default: 12 residents** (`DEFAULT_AGENTS=12`). The 12 are the story cast:
  - Valentine's party: Isabella Rodriguez, Maria Lopez, Klaus Mueller, Ayesha Khan, Hailey Johnson.
  - Sam's mayoral run: Sam Moore, Jennifer Moore, Tom Moreno, Latoya Williams, John Lin, Mei Lin, Eddy Lin.
- **Full Smallville: 25 residents.** Use the "25" button in the UI, or start with `DEFAULT_AGENTS=25`.
- The paper gives no reason for choosing 25 agents. Its diffusion results are percentages: the party reached 13 of 25 (52%) and Sam's mayoral run reached 8 of 25 (32%).

## Every Smallville task: what the original used, and what Tinyville uses now

All non-LLM work runs on the CPU. "GPU LLM" means the main Qwen3-1.7B model. The CPU small LLM (Qwen3-0.6B) is used only when `CPU_LLM=on`. Costs below 1 second are rough measurements or estimates from the box; GPU times are based on the Jetson's previously observed average of 6.2 s per call.

| Task | Original Stanford code | Tinyville now | Where it runs | Rough cost per call |
| --- | --- | --- | --- | --- |
| Perception (what is nearby) | Code: scans tiles within the agent's vision radius and stores nearby events | Code: map-tile lookup for the current place; compares residents every 3 sim-minutes to find encounters. Does not store every observed event | Code, CPU | < 0.1 ms |
| Pathfinding and movement | Code: path finder over the map | Code: cached A*; finds a new route if a chat interrupted the old one; moves up to 3 tiles per sim-minute | Code, CPU | ~2 ms new route, ~0.001 ms cached |
| Choosing a location, room or object | LLM prompts choose the sector, then the room, then the object | Code: the schedule names the place; `Maze.pick_tile` picks a reachable tile. Does not separately choose an object for each action | Code, CPU | < 0.1 ms |
| Wake-up and bed time | LLM prompt | Code: fixed times in each resident's schedule | Code, CPU | < 0.1 ms |
| Daily plan | LLM prompt writes a broad daily plan | Code: persona-specific schedule templates (`SCHEDULES`) | Code, CPU | < 0.1 ms |
| Daily status and intent | LLM prompts rewrite the resident's status from recent memories | GPU LLM writes one short intent per resident, batched 5 per call. Optional CPU small LLM takes this job | GPU LLM; CPU small LLM if `CPU_LLM=on` | ~6–10 s per batch |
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
| Reflections | LLM prompts generate questions, insights and evidence | MiniLM finds the most representative memories of the day and extracts key topics. Additional nightly LLM insight when the GPU has headroom (`LLM_REFLECTIONS=auto`, default) | Non-LLM AI, CPU; optional insight on GPU LLM or CPU small LLM | ~10–30 ms; ~5–6 s for optional LLM insight |
| Player interview | LLM prompt with the persona and memories | GPU LLM answers using the four most relevant memories; submitted directly without waiting in the background queue | GPU LLM | ~3–6 s |
| Player whisper | LLM prompt turns the whisper into an inner thought | Code: stores the whisper directly as an important memory and updates known news | Code, CPU | < 0.1 ms |

## Tasks taken off the LLM
Tinyville no longer asks an LLM to write daily or hourly plans, decompose tasks, choose locations, score or store memories, decide whether to react, summarize conversations or relationships, or produce default reflections. Resident schedules are now more predictable and less varied than the original's, and small talk repeats more often. Since v0.3 the main LLM writes news conversations, as much small talk as the budget allows, nightly reflections when there is spare GPU time, and interviews.

## LLM roles in the previous and current Tinyville

These figures count the requests each version generated over 24 sim-hours with an instant stub and the same seed (42), before queue limits discarded any. The previous Tinyville used for "before" is commit 31e1f67. Calls are per sim-hour.

| Previous Tinyville role | Share before (25 agents) | Before: 12 agents | After: 12 agents | Before: 25 agents | After: 25 agents | Replacement | Quality lost | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Daily planning | 5.2% | 0.75 | 0.25 (batched intents) | 1.50 | 0.42 (batched intents) | Persona schedule templates, plus one short LLM intent per resident | Less day-to-day variation | Mostly offloaded |
| Conversations, including small talk | 88.6% | 8.25 | 0.08 | 25.33 | 0.17 | MiniLM line bank, template news lines, affinity matrix and escalation scorer | Small talk is less original; some news still gets LLM dialogue | Mostly offloaded |
| Reflections | 6.1% | 0.71 | 0 | 1.75 | 0 | MiniLM central memories and keyword extraction | Less personal, written insight | Offloaded; LLM optional |
| Interviews | Player-driven | On demand | On demand | On demand | On demand | None | None | Kept on GPU LLM |
| Escalate decision | Not a separate LLM role | 0 | 0 | 0 | 0 | Logistic-regression scorer | None compared with before | No LLM |
| **Total** | **100%** | **9.71** | **0.33** | **28.58** | **0.58** | | | **96.6% fewer (12), 98.0% fewer (25)** |

The live Jetson run of the previous version completed 68 calls in about 8 sim-hours with 25 agents at speed 2 (8.5 per sim-hour), including 65 conversations, and its queue stayed near 24. That completed rate was limited by the GPU; the previous version generated more requests than it could serve.

## LLM budget
### Adaptive budget (v0.3)
Capacity per sim-hour = parallel slots ÷ recent latency per conversation call × 60 ÷ simulation speed. The target is `LLM_BUDGET_FRACTION` (default 0.45) of that capacity. A token bucket admits conversations, pre-fetches and nightly reflections; daily-intent calls on the same GPU also consume budget. New LLM conversations start only when a slot is free; otherwise residents use template dialogue.

With the Jetson's v0.2 measurement of 2.2 s per call and 2 slots:

| Speed | Capacity (calls per sim-hour) | Target at 45% |
| --- | --- | --- |
| 2× (default) | ~27 | ~12 |
| 5× | ~11 | ~4.9 |

The target is the same for 12 and 25 residents. Twelve residents meet less often, so at 2× they may use less than the target; 25 residents usually come closer to it.

### Historical budget (v0.2)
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

Before the redesign, the live Jetson made 68 calls in about 8 sim-hours at 25 agents and speed 2 (~8.5 per sim-hour), and the queue stayed at ~24.

Queue rules: priority is interview > daily intent > news conversation > reflection. The queue holds at most 8 jobs, each type has its own cap, stale jobs are dropped (a chat whose pair walked apart, or an intent for a past day), and per-type rate limits apply. `/health` reports calls by type, dropped counts by reason, queue depth, the share of agents with a fresh plan, and template vs LLM conversation counts.

## Optional second LLM on the CPU (`CPU_LLM=on`)
A second `llama-server` runs Qwen3-0.6B Q4_K_M on the CPU only (`-ngl 0`, 2 threads) and takes the daily intent and reflection jobs. It is **off by default**:
- Measured on the box (2 threads): Qwen3-0.6B Q4_K_M 21.9 tok/s generation, intent batch ~5.6 s. SmolLM2-360M 30.7 tok/s and SmolLM2-135M ~185 tok/s, but both gave unusable output (numbers, copied prompts, invented names).
- The 0.6B intents were valid but weaker: they appended dates like "2024-02-14", and Sam said he was planning the Valentine's party.
- With so few short jobs left (3–5 intent batches a day), the GPU has plenty of spare capacity, so the second model adds ~0.5 GB of memory for little gain.
- The model is not baked into the image. To use it, mount the GGUF and set `CPU_LLM=on` and `CPU_LLM_MODEL_PATH`. If the CPU server is not healthy, those jobs fall back to the GPU.

| Job | Default (`CPU_LLM=off`) | `CPU_LLM=on` |
| --- | --- | --- |
| Interview reply | GPU Qwen3-1.7B | GPU Qwen3-1.7B |
| News conversation | GPU Qwen3-1.7B | GPU Qwen3-1.7B |
| Daily intent batch | GPU Qwen3-1.7B | CPU Qwen3-0.6B |
| Nightly reflection insight (optional) | GPU Qwen3-1.7B | CPU Qwen3-0.6B |
| Small talk | GPU Qwen3-1.7B within the adaptive budget; otherwise template lines | GPU Qwen3-1.7B within the adaptive budget; otherwise template lines |
| Escalate decision | No LLM | No LLM |

## Information diffusion (2 sim-days, LLM off, average over 7 seeds)
| Town | Valentine's party | Sam's mayoral run |
| --- | --- | --- |
| 12 residents (story cast) | 51% | 48% |
| 25 residents (Full Smallville) | 71% | 46% |
| Paper (25 agents) | 52% | 32% |

Before tuning, news was always passed on and both stories reached 100%.

## Performance (box, CPU)
- Sim tick: 0.20 ms per sim-minute at 12 residents, 0.68 ms at 25.
- Process CPU while the sim runs: about 2% of one core with the background ticker.
- Memory after 2 sim-days: ~108 MB at both 12 and 25 residents, and ~113 MB after 7 sim-days at 25 (Python process only, excluding llama.cpp).
- The browser gets compact state (`/api/state?compact=1`) and interpolates sprite movement between updates. Speech bubbles show an opening line instantly, and LLM lines appear when the reply is ready.

## Local LLM stack
- **Model:** `Qwen3-1.7B-Q4_K_M.gguf` (1.11 GB, Apache-2.0) on `llama.cpp` CUDA (`b13584`, SM 8.7, Flash Attention + Q8_0 KV cache, thinking off, JSON-schema constrained output, shared prompt prefix for cache reuse).
- **Slots:** `-np 2` by default (`LLAMA_PARALLEL`), context 4096 (`LLM_CTX`).
- **Embeddings:** `all-MiniLM-L6-v2` int8 ONNX (22 MB) on the CPU.

## Running locally
```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
PORT=8093 LLAMA_URL=http://127.0.0.1:8092 python3 app/server.py
```

## AdmiralOS / Jetson deployment
- **Image:** `ghcr.io/mohammedterryjack/tinyville:jetson` (`linux/arm64`)
- **Port:** `8093` (health check: `GET /health`)
- **GPU:** `isolateDevices: false` (AdmiralOS injects `libcuda.so.1` and the GPU device nodes).

## Licence & credits
Licensed under **Apache-2.0** (see `LICENSE` and `NOTICE`). Derived from [joonspk-research/generative_agents](https://github.com/joonspk-research/generative_agents) (Park et al., 2023). Smallville pixel-art credits: PixyMoon (background), LimeZu (interiors/furniture), ぴぽ / pipohi (characters).

## Configuration
| Variable | Default | Meaning |
| --- | --- | --- |
| `DEFAULT_AGENTS` | `12` | Starting population; `25` for Full Smallville |
| `DEFAULT_SPEED` | `2` | Sim-minutes per real second |
| `PORT` | `8093` | Web server port |
| `LLAMA_PARALLEL`, `LLM_WORKERS` | `2` | Parallel slots and workers for the main model |
| `LLM_CTX` | `4096` | Main model context size |
| `LLAMA_THREADS` | `4` | Main model CPU threads |
| `LLM_INTENT_BATCH` | `5` | Residents per daily-intent call (maximum 6) |
| `LLM_QUEUE_MAX` | `8` | Maximum queued jobs per model |
| `LLM_CAP_INTENT`, `LLM_CAP_CONV`, `LLM_CAP_REFLECT` | `5`, `4`, `1` | Maximum queued jobs of each type |
| `LLM_CONV_PER_MIN`, `LLM_REFLECT_PER_MIN` | `0`, `0` | Optional fixed real-time rate limits; `0` leaves the adaptive budget in control |
| `LLM_CONV_PER_AGENT_DAY`, `LLM_CONV_PER_PAIR_DAY` | `40`, `6` | Safety caps on daily LLM conversations |
| `LLM_CONVERSATIONS` | `1` | Set to `0` to disable LLM conversation rewrites |
| `LLM_REFLECTIONS` | `auto` | `auto`: nightly LLM reflections when there is headroom; `1`: always; `0`: never |
| `LLM_ADAPTIVE` | `1` | Use the adaptive LLM budget |
| `LLM_BUDGET_FRACTION` | `0.45` | Target share of measured LLM capacity |
| `LLM_LATENCY_DEFAULT_S` | `2.5` | Latency assumed before the first LLM call finishes |
| `LLM_PREFETCH` | `1` | Prepare small talk for residents who are about to meet |
| `LLM_PREFETCH_TTL_S` | `45` | Real seconds before an unused pre-fetched conversation expires |
| `LLM_CONV_TIMEOUT_S` | `15` | Real seconds a pair waits for an LLM reply before using template lines |
| `LLM_CONV_LINE_S` | `2.5` | Real seconds each LLM conversation line is shown |
| `CHAT_COOLDOWN_MIN` | `50` | Sim-minutes before the same pair talks again |
| `NEWS_SHARE_PROB`, `MAYOR_SHARE_PROB` | `0.06`, `0.02` | Chance of sharing each news item in an encounter |
| `MEMORY_MAX_NODES` | `120` | Memories kept per resident |
| `CPU_LLM` | `off` | Enable the optional second model on the CPU |
| `CPU_LLM_MODEL_PATH` | `/app/models/cpu/Qwen3-0.6B-Q4_K_M.gguf` | Mounted CPU model file |
| `CPU_LLM_THREADS` | `2` | CPU model threads |

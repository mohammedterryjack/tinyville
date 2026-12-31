# Tinyville

Stanford's **Generative Agents (Smallville)** (Park et al., UIST '23, [arXiv 2304.03442](https://arxiv.org/abs/2304.03442)) adapted to run **100% locally on an NVIDIA Jetson Orin Nano (8 GB, 15W)** with no cloud APIs.

## Town size
- **Default: 12 residents** (`DEFAULT_AGENTS=12`). The 12 are the story cast:
  - Valentine's party: Isabella Rodriguez, Maria Lopez, Klaus Mueller, Ayesha Khan, Hailey Johnson.
  - Sam's mayoral run: Sam Moore, Jennifer Moore, Tom Moreno, Latoya Williams, John Lin, Mei Lin, Eddy Lin.
- **Full Smallville: 25 residents.** Use the "25" button in the UI, or start with `DEFAULT_AGENTS=25`.
- The paper gives no reason for choosing 25 agents. Its diffusion results are percentages: the party reached 13 of 25 (52%) and Sam's mayoral run reached 8 of 25 (32%).

## Every Smallville task: what the original used, and what Tinyville uses now

| Task | Original Stanford code | Tinyville now | Where it runs | Rough cost per call |
| --- | --- | --- | --- | --- |
| Perception (what is nearby) | Code: reads nearby tiles, agents and events from the maze | Code: same maze lookups, checked every 3 sim-minutes for encounters | CPU | < 0.1 ms |
| Choosing a location / arena / object | LLM prompt picks the sector, arena and object for the next action | Code: the active schedule block names the sector; `Maze.pick_tile` picks a reachable tile in the town's main walkable area | CPU | < 0.1 ms |
| Pathfinding / movement | Code: A* on the maze | Code: A* with a cache; agents re-path if a chat interrupted them | CPU | ~2 ms new route, ~0.001 ms cached |
| Daily plan | LLM prompt writes the day's broad plan | Code: persona-seeded schedule templates (`SCHEDULES`), with the party inserted for agents who know about it | CPU | < 0.1 ms |
| Daily "intent" line (flavour) | Not in the original (part of the daily plan) | GPU LLM Qwen3-1.7B, one batched call for up to 5 residents per day. With `CPU_LLM=on` it moves to the small CPU LLM Qwen3-0.6B | GPU (CPU if `CPU_LLM=on`) | ~6–10 s per batch on the Jetson GPU; ~5.6 s on the box CPU for 0.6B |
| Hourly plan / task decomposition | LLM prompts break the day into hours, then into 5–15 minute tasks | Code: schedule blocks are the hourly plan; the activity text and the location always come from the same block | CPU | < 0.1 ms |
| Importance (poignancy) scoring | LLM prompt scores each memory 1–10 | Code: keyword and novelty heuristic (`score_importance`) | CPU | < 0.1 ms |
| Embeddings | OpenAI embedding API | Non-LLM AI model: all-MiniLM-L6-v2 int8 ONNX, with an LRU cache capped at 2048 entries | CPU | ~2 ms uncached, ~0 ms cached |
| Memory retrieval | Code over embeddings: recency + importance + relevance | Code over MiniLM embeddings with the same three factors (weights 0.6 / 0.8 / 1.6); memory stream capped at 320 nodes per agent, story memories kept | CPU | < 1 ms |
| Deciding whether to react to another agent | LLM prompt decides whether to talk | Code: distance, same public place, pair cooldown (`CHAT_COOLDOWN_MIN`), and a 35% chance of stopping when walking past | CPU | < 0.1 ms |
| Small talk | LLM prompt writes the dialogue | Non-LLM AI: a line bank retrieved by MiniLM similarity, filtered by tone (new/familiar), time of day and place, with slot filling (`LineBank`) | CPU | ~5–10 ms per chat |
| Relationship / tone | Implicit in LLM prompts and memory | Code: affinity matrix updated after each chat (`Relationships`) | CPU | < 0.01 ms |
| Escalate decision (should this chat use the LLM?) | Not in the original (every chat used the LLM) | Non-LLM AI: a small logistic-regression scorer on news, first meeting, affinity, idle and social hour (`EscalationScorer`), plus per-agent and per-pair daily caps | CPU | < 0.01 ms |
| News sharing (party, mayoral run) | LLM dialogue, and the listener stores the news | Code: template news lines; the news is stored straight away. Each topic is passed on with probability `NEWS_SHARE_PROB`=0.05 (party) or `MAYOR_SHARE_PROB`=0.02, ×2.2 when Isabella or Sam is the teller | CPU | < 0.1 ms |
| News conversation wording | LLM prompt writes the dialogue | GPU LLM Qwen3-1.7B rewrites some news chats (3 turns); the template text shows instantly and is replaced when the LLM replies | GPU | ~6–8 s |
| Reflections | LLM prompts: focal points, then insights | Non-LLM AI at night: central memories by MiniLM centroid plus KeyBERT-style keywords. Optional one LLM insight per agent per night (`LLM_REFLECTIONS=1`), routed to the CPU small LLM when `CPU_LLM=on` | CPU (LLM insight: GPU, or CPU small LLM) | ~10–30 ms in code; ~5 s if the LLM insight is on |
| Interviews (player asks an agent) | LLM prompt with retrieved memories | GPU LLM Qwen3-1.7B with the top retrieved memories; always top priority | GPU | ~3–6 s |
| Whispers (player plants a memory) | Code: stores the memory | Code: stores the memory and updates what the agent knows | CPU | < 0.1 ms |
| Emoji / current action description | LLM prompt | Code: emoji and activity from the schedule block | CPU | < 0.01 ms |

### Tasks offloaded from the LLM
Daily plans, hourly plans and task decomposition, location choice, importance scoring, embeddings, reaction decisions, small talk, most news-chat wording, reflections, and the escalate decision. The LLM is kept only for the daily intent line, some news conversations, optional nightly insights, and player interviews.

## LLM budget
The Jetson GPU answers about one call every 6 s per slot. With 2 slots (`-np 2`) that is about 20 calls per real minute.

| Speed | Real seconds per sim-hour | Calls available per sim-hour |
| --- | --- | --- |
| 1× | 60 | ~20 |
| 2× (default) | 30 | ~10 |
| 5× | 12 | ~4 |

Demand after the redesign (measured with real llama.cpp on the box):

| Town | Intent batches per sim-day | News chats sent to the LLM per sim-day | Calls per sim-hour | Headroom at 5× (4 per sim-hour) |
| --- | --- | --- | --- | --- |
| 12 residents | 3 (12 ÷ 5) | ~1–3 | ~0.2–0.3 | ~15× |
| 25 residents | 5 (25 ÷ 5) | ~2–5 | ~0.3–0.4 | ~10× |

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
| Interview / whisper reply | GPU Qwen3-1.7B | GPU Qwen3-1.7B |
| News conversation | GPU Qwen3-1.7B | GPU Qwen3-1.7B |
| Daily intent batch | GPU Qwen3-1.7B | CPU Qwen3-0.6B |
| Nightly reflection insight (optional) | GPU Qwen3-1.7B | CPU Qwen3-0.6B |
| Small talk, escalate decision | No LLM | No LLM |

## Information diffusion (2 sim-days, LLM off, average over 7 seeds)
| Town | Valentine's party | Sam's mayoral run |
| --- | --- | --- |
| 12 residents (story cast) | 50% | 42% |
| 25 residents (Full Smallville) | 54% | 30% |
| Paper (25 agents) | 52% | 32% |

Before tuning, news was always passed on and both stories reached 100%.

## Performance (box, CPU)
- Sim tick: 0.20 ms per sim-minute at 12 residents, 0.68 ms at 25.
- Process CPU while the sim runs: about 2% of one core with the background ticker.
- Memory after 2 sim-days: ~106 MB RSS at 12, ~141 MB at 25. A 7-day soak stays bounded.
- The browser gets compact state (`/api/state?compact=1`) and interpolates sprite movement between updates. Speech bubbles show template lines instantly.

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

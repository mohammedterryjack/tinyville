# Tinyville

**Stanford's Smallville generative agents, running fully offline on an NVIDIA Jetson Orin Nano Super 8 GB.**

![Tinyville town running, with the live town feed](docs/media/town-demo.gif)

## What it is

A small pixel-art town where villagers follow their daily routines, chat, remember things and pass on news. Isabella is inviting people to her Valentine's party, and Sam is running for mayor. No cloud APIs are needed.

- **25 villagers** by default: Full Smallville.
- **Lighter story cast:** switch to the two story groups with the **12** button.
- Click a resident to see their plans and memories, ask them a question or whisper a rumor.

## Screenshots

<table>
  <tr>
    <td width="50%"><a href="docs/media/conversation.png"><img src="docs/media/conversation.png" alt="Mei and John talking, with a speech bubble"></a><br><sub>Residents stop to chat</sub></td>
    <td width="50%"><a href="docs/media/town-overview.png"><img src="docs/media/town-overview.png" alt="Town overview with 12 residents and the live feed"></a><br><sub>Watch news spread through town</sub></td>
  </tr>
  <tr>
    <td width="50%"><a href="docs/media/resident-plan.png"><img src="docs/media/resident-plan.png" alt="Sam Moore's daily plan and interview panel"></a><br><sub>Follow a resident through their day</sub></td>
    <td width="50%"><a href="docs/media/resident-memories.png"><img src="docs/media/resident-memories.png" alt="Latoya Williams's plan and memory stream"></a><br><sub>See what a resident remembers</sub></td>
  </tr>
</table>

<a href="docs/media/full-smallville.png"><img src="docs/media/full-smallville.png" alt="Full Smallville preset with 25 residents" width="100%"></a>

<sub>Full Smallville with all 25 residents. Images and the GIF were captured from v0.3.1 running locally on a PC.</sub>

## How it works

The GPU writes the personal touches. The CPU keeps the town moving.

| Task | Handled by | How |
| --- | --- | --- |
| Conversations & diffusion | GPU LLM (strict JSON) | Retrieves top-3 MiniLM memories per speaker, writes 2 spoken lines + summary memo + relationship note, and detects emergent news & party RSVP/replan |
| Decide-to-talk | GPU LLM (GBNF grammar) | Compact ~16-token constrained choice on salient encounters (gated by proximity & cooldown) |
| Daily plans & destinations | GPU LLM (constrained enums) | Morning batches choose wake hour, intent, RSVP and schedule overrides; daytime batches choose next valid sector & arena |
| Interviews | GPU LLM | Answers your questions using the resident's most relevant memories; takes top priority |
| Reflections & poignancy | CPU embeddings + GPU LLM | Nightly (21:30) and poignancy-triggered (accumulator ≥ 150) reflections on substantive memories; optional batched LLM poignancy |
| Fallback small talk | CPU embeddings | MiniLM line bank when the GPU is busy or over budget (never spreads news) |
| Movement & spatial lookup | CPU code | Cached A* pathfinding, tile picking within arenas, and static emojis |

The LLM aims to use about **80% of its measured capacity with 25 residents**, or **45% with 12**. News comes first, then first meetings and close friends, then other small talk. If the model is busy or takes more than 15 seconds, residents use prepared lines instead. Each generated line stays on screen for 2.5 seconds, and the town itself never pauses.

Compared with the original Stanford version, Tinyville's schedules are more predictable, and fallback small talk repeats more often. See the [technical details](docs/TECHNICAL.md) for a task-by-task comparison.

## Performance

**v0.4 local fidelity & dynamics benchmark (5 seeds, 2 full sim-days, local deterministic stub LLM — live Jetson v0.4 measurements to follow):**

| Metric (5-seed avg, 2 sim-days) | v0.3.1 legacy (LLM off, coin-flip) | v0.4 emergent (local stub LLM) |
| --- | ---: | ---: |
| Unique pairs met (12 / 25 residents) | 58.8% / 59.8% | **78.5% / 79.4%** |
| Pairs never met (12 / 25 residents) | 41.2% / 40.2% | **21.5% / 20.6%** |
| Day-2 chats repeating Day-1 pairs (12 / 25) | 89.3% / 76.2% | **64.1% / 60.4%** |
| Share of encounters at Hobbs Cafe (12 / 25) | 36.1% / 42.7% | **29.0% / 41.1%** |
| Informed residents attending party (12 / 25) | 100.0% / 100.0% (forced flag) | **60.0% / 51.2%** (RSVP decision) |
| Unthrottled LLM calls / sim-hr (12 / 25) | 0.0 / 0.0 | **7.1 / 27.2** (adaptive budget caps ≤ 25.2 at 2×) |
| Average / slowest tick on CPU (12 / 25) | 0.1–0.2 ms / 5.6–11.9 ms | **0.1–0.4 ms / 7.5–22.6 ms** |

*Note: v0.3.1 diffusion numbers were driven by probabilistic coin flips (`NEWS_SHARE_PROB=0.06`, `MAYOR_SHARE_PROB=0.02`), not emergent LLM decisions. In v0.4, template chats never spread news; legacy coin-flip mode is off by default (`LEGACY_DIFFUSION=0`).*

Previous live Jetson Orin Nano baseline (**v0.3.1**, 12 residents at 2× speed, 12 real minutes through nightfall):

| Metric | Result |
| --- | --- |
| LLM-written conversations shown | 105 |
| Discarded conversations / timeouts | 0 / 0 |
| Average wait for dialogue | ~1.1 s |
| Average LLM latency | ~1.2 s |
| Maximum LLM queue | 3 |
| Activity and location mismatches | 0 |
| Nightly reflections | 12 |
| Average simulation tick | ~1.3–2.4 ms |
| Slowest simulation tick | 53 ms (v0.3: 485 ms at nightfall) |
| App CPU usage | 0.2–3% |

**Fewer LLM calls.** The v0.2 redesign moved most tasks off the LLM. This benchmark ran 24 simulated hours with an instant stub model and the same seed, counting requests before any were dropped.

| Town | Before (calls / sim-hour) | After v0.2 (calls / sim-hour) | Reduction |
| --- | ---: | ---: | ---: |
| 12 residents | 9.71 | 0.33 | **96.6%** |
| 25 residents | 28.58 | 0.58 | **98.0%** |

Since v0.3, Tinyville uses spare GPU time for additional conversations and reflections, so live runs make more LLM calls than this baseline.

## Run it

### AdmiralOS

| Setting | Value |
| --- | --- |
| Image | `ghcr.io/mohammedterryjack/tinyville:jetson` (`linux/arm64`) |
| Port | `8093` |
| GPU | `isolateDevices: false` |
| Health check | `GET /health` |

Open `http://<jetson-ip>:8093`.

### Docker

On a Jetson Orin Nano with JetPack 6.2.1 and the NVIDIA container runtime:

```bash
docker run -d --name tinyville --runtime nvidia -p 8093:8093 \
  ghcr.io/mohammedterryjack/tinyville:jetson
```

Open `http://<jetson-ip>:8093`. Both models are included in the image. To build it yourself on the Jetson, run `docker build -f Dockerfile.jetson -t tinyville .`

### From source

```bash
git clone https://github.com/mohammedterryjack/tinyville.git
cd tinyville
python3 -m pip install numpy onnxruntime json-repair

# Try the town without an LLM
LLM_DISABLED=1 python3 app/server.py
```

Then open `http://localhost:8093`.

<details>
<summary>Run from source with both local models, and run tests</summary>

Download the models:

```bash
mkdir -p models/llm models/minilm
curl -L -o models/llm/Qwen3-1.7B-Q4_K_M.gguf \
  https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf
curl -L -o models/minilm/model_quantized.onnx \
  https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model_quantized.onnx
curl -L -o models/minilm/vocab.txt \
  https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/vocab.txt
```

In one terminal, start [llama.cpp](https://github.com/ggml-org/llama.cpp)'s server (use `-ngl 0` to run on the CPU):

```bash
llama-server -m models/llm/Qwen3-1.7B-Q4_K_M.gguf --host 127.0.0.1 --port 8092 \
  -c 4096 -t 4 -np 2 -ngl 99
```

In a second terminal, start Tinyville:

```bash
PORT=8093 LLAMA_URL=http://127.0.0.1:8092 \
EMBED_MODEL_DIR="$PWD/models/minilm" python3 app/server.py
```

Run the tests:

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

</details>

## Config

| Variable | Default | Meaning |
| --- | --- | --- |
| `DEFAULT_AGENTS` | `25` | Starting population; `25` for Full Smallville |
| `DEFAULT_SPEED` | `2` | Simulated minutes per real second |
| `PORT` | `8093` | Web server port |
| `LLM_BUDGET_FRACTION` | `0.80` / `0.45` | Target share of measured LLM capacity (0.05–0.9); default 0.80 for more than 12 residents, 0.45 for 12 or fewer |
| `LLM_CONVERSATIONS` | `1` | Set to `0` to turn off LLM-written conversations |
| `LLM_REFLECTIONS` | `auto` | `auto`: when the GPU has spare time; `1`: always; `0`: never |
| `LLM_DISABLED` | `0` | Set to `1` to run without the LLM |

Add `-e DEFAULT_AGENTS=25` to the Docker command to override a setting.

<details>
<summary>Advanced settings</summary>

| Variable | Default | Meaning |
| --- | --- | --- |
| `HOST` | `0.0.0.0` | Web server bind address |
| `LLAMA_URL` | `http://127.0.0.1:8092` | URL of the llama.cpp server |
| `EMBED_MODEL_DIR` | `/app/models/minilm` | Directory containing the MiniLM model and vocabulary |
| `START_LLAMA` | `1` | Docker only: set to `0` to use an external llama.cpp server |
| `LLAMA_PARALLEL`, `LLM_WORKERS` | `2` | Parallel slots and workers for the main model |
| `LLM_CTX` | `4096` | Main model context size |
| `LLAMA_THREADS` | `4` | Main model CPU threads |
| `LLM_INTENT_BATCH` | `5` | Residents per daily-intent call (maximum 6) |
| `LLM_QUEUE_MAX` | `8` | Maximum queued jobs per model |
| `LLM_CAP_INTENT`, `LLM_CAP_CONV`, `LLM_CAP_REFLECT` | `5`, `4`, `1` | Maximum queued jobs of each type |
| `LLM_CONV_PER_MIN`, `LLM_REFLECT_PER_MIN` | `0`, `0` | Optional fixed real-time rate limits; `0` leaves the adaptive budget in control |
| `LLM_CONV_PER_AGENT_DAY`, `LLM_CONV_PER_PAIR_DAY` | `40`, `6` | Safety caps on daily LLM conversations; with spare budget, a pair may reach twice its cap |
| `LLM_ADAPTIVE` | `1` | Use the adaptive LLM budget |
| `LLM_LATENCY_DEFAULT_S` | `2.5` | Latency assumed before the first LLM call finishes |
| `LLM_PREFETCH` | `1` | Prepare small talk for residents who are about to meet |
| `LLM_PREFETCH_TTL_S` | `45` | Real seconds before an unused pre-fetched conversation expires |
| `LLM_CONV_TIMEOUT_S` | `15` | Real seconds a pair waits for an LLM reply before using prepared lines |
| `LLM_CONV_LINE_S` | `2.5` | Real seconds each LLM conversation line is shown |
| `CHAT_COOLDOWN_MIN` | `50` | Simulated minutes before the same pair talks again |
| `LLM_DECIDE_TO_TALK` | `1` | Use compact GBNF LLM calls on salient encounters |
| `LLM_DESTINATIONS` | `1` | Use batched constrained-enum LLM destination choice at plan boundaries |
| `LLM_POIGNANCY` | `auto` | Batched LLM poignancy for non-routine memories (`auto`, `1`, `0`) |
| `SCHEDULE_JITTER_MIN` | `15` | Per-day departure jitter (±minutes) for template fallback schedules |
| `LEGACY_DIFFUSION` | `0` | Off by default; set to `1` only to compare legacy coin-flip news spreading |
| `LLM_CAP_DECIDE`, `LLM_CAP_DEST`, `LLM_CAP_POIGNANCY` | `3`, `2`, `1` | Queue caps per new v0.4 job type |
| `NEWS_SHARE_PROB`, `MAYOR_SHARE_PROB` | `0.06`, `0.02` | Legacy comparison only (inactive unless `LEGACY_DIFFUSION=1`) |
| `MEMORY_MAX_NODES` | `120` | Memories kept per resident |

</details>

## Changelog

| Version | Highlights |
| --- | --- |
| 0.4.3 | Stop llama.cpp's host prompt cache from growing until the Jetson container is OOM-killed (--cache-ram 0) |
| 0.4.2 | Fewer conversation fallbacks with 25 residents: larger budget, one bounded waiting conversation, larger poignancy batches, RSVP retries, and waiting for the model at startup |
| 0.4.1 | Off-tick midday reflections (3× lower max tick), Oakwood JSON repair, Stanford-adapted neutral prompts with dialogue-grounded flags & batched RSVP resolution, hourly destinations, poignancy gating, weighted budget, and 25-agent default (12 kept as light option) |
| 0.4 | Faithful LLM roles: memory-grounded chats written to memory, emergent diffusion & RSVP attendance, GBNF decide-to-talk, constrained destination & plan batches, qualitative relationship notes, and unbiased salience |
| 0.3.1 | Background nightly reflections for smoother nights; cleaner dialogue; removed the spare CPU LLM |
| 0.3 | Adaptive LLM budget, pre-written conversations and smoother speech bubbles |
| 0.2 | Most tasks moved off the LLM; default town changed to 12 residents |
| 0.1 | First fully local version for the Jetson, with a live web UI |

See the [full changelog](docs/CHANGES.md) for details.

## Credits

- **Paper:** Joon Sung Park et al., [Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442), UIST '23 (arXiv 2304.03442).
- **Original code:** [joonspk-research/generative_agents](https://github.com/joonspk-research/generative_agents).
- **Smallville pixel art:** PixyMoon (background), LimeZu (interiors/furniture), ぴぽ / pipohi (characters).
- **Models:** [Qwen3-1.7B](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF) and [all-MiniLM-L6-v2](https://huggingface.co/Xenova/all-MiniLM-L6-v2).

## License

[Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attributions.

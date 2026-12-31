# Tinyville

**Stanford's Smallville generative agents, running fully offline on an NVIDIA Jetson Orin Nano Super 8 GB.**

![Tinyville town running, with the live town feed](docs/media/town-demo.gif)

## What it is

A small pixel-art town where villagers follow their daily routines, chat, remember things and pass on news. Isabella is inviting people to her Valentine's party, and Sam is running for mayor. No cloud APIs are needed.

- **12 villagers** by default: the two story groups.
- **Full Smallville:** switch to all 25 residents with the **25** button.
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
| Daily intents | GPU LLM | Qwen3-1.7B writes a short intent per resident, in batches of five |
| Conversations | GPU LLM | Writes news conversations and small talk when there's spare capacity, sometimes before two residents meet |
| Fallback small talk | CPU embeddings | MiniLM picks a matching line from a bank and code fills in names and activities |
| Interviews | GPU LLM | Answers your questions using the resident's most relevant memories; takes top priority |
| Reflections | CPU embeddings + GPU LLM | After 21:30, a background worker picks out the day's key memories; the LLM adds an insight if the GPU has spare time |
| Schedules and locations | CPU code | Persona schedules decide where each resident goes and what they do |
| Movement and encounters | CPU code | Cached A* pathfinding and map lookups |
| Memory, relationships and news | CPU code + embeddings | Keyword scoring, MiniLM memory search and an affinity matrix; whispers are stored directly as memories |

The LLM aims to use about **45% of its measured capacity**. News comes first, then first meetings and close friends, then other small talk. If the model is busy or takes more than 15 seconds, residents use prepared lines instead. Each generated line stays on screen for 2.5 seconds, and the town itself never pauses.

Compared with the original Stanford version, Tinyville's schedules are more predictable, and fallback small talk repeats more often. See the [technical details](docs/TECHNICAL.md) for a task-by-task comparison.

## Performance

Live on the Jetson Orin Nano: **v0.3.1, 12 residents at 2× speed, 12 real minutes through nightfall**.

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
| `DEFAULT_AGENTS` | `12` | Starting population; `25` for Full Smallville |
| `DEFAULT_SPEED` | `2` | Simulated minutes per real second |
| `PORT` | `8093` | Web server port |
| `LLM_BUDGET_FRACTION` | `0.45` | Target share of measured LLM capacity (0.05–0.9) |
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
| `NEWS_SHARE_PROB`, `MAYOR_SHARE_PROB` | `0.06`, `0.02` | Chance of sharing party news and election news in an encounter |
| `MEMORY_MAX_NODES` | `120` | Memories kept per resident |

</details>

## Changelog

| Version | Highlights |
| --- | --- |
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

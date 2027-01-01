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

The local language model writes conversations and daily plans, using each resident's retrieved memories. News spreads through those conversations, as in Stanford's original. After talking, residents save a planning thought that they retrieve when planning or revising their day. A resident goes to the party only if their own plan includes it. The CPU handles movement and memory retrieval. Residents wait for the model, and the simulation clock slows while it works. See the [technical details](docs/TECHNICAL.md).

## Live results (v0.6.0)

Jetson Orin Nano Super, 25 residents, Qwen3-1.7B, from Monday 08:16 to Tuesday 19:01 in simulated time, compared with Stanford ([arXiv 2304.03442](https://arxiv.org/abs/2304.03442)).

| | Stanford | Tinyville v0.6.0 |
| --- | --- | --- |
| Heard about the party | 13/25 | 22/25 |
| Heard about the mayoral run | 8/25 | 14/25 |
| Party | 5 of 12 invited residents attended | Only the host put the party in her plan |

News spread as in the original, but to more residents. The 1.7B model rarely puts the party in residents' own plans: only Isabella, the host, planned it. Klaus and Tamara happened to be at Hobbs Cafe during the party, Klaus for a long lunch and Tamara for dinner with Carmen.

> **Francisco Lopez:** "Hi Isabella, I heard the Valentine's party is coming up. Are you hosting it?"
>
> **Isabella Rodriguez:** "Yes, I'm hosting the Valentine's party. We need to make sure the cafe is open for dinner and that the guests can come. Let me know if you need anything else."

The slowest tick was 72 ms, with 0 restarts and 0 tick errors. Fail-safes accounted for 0.5%, and the model was called about 58 times per simulated hour.

Qwen3-1.7B is the default. Qwen3-4B is optional with `LLM_MODEL=4b`; in tests it was slower (about 13.8 s vs 5.6 s per call) and no better at planning.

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
| `LLM_MODEL` | `1.7b` | `1.7b` for Qwen3-1.7B, or `4b` for Qwen3-4B (Docker image) |
| `PORT` | `8093` | Web server port |
| `SIM_LLM_BACKLOG_MAX` | `4` | Pending LLM jobs at which the simulation clock slows further; the clock holds at three times this value, or while every awake resident is waiting |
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
| `LLM_CONV_LINE_S` | `2.5` | Real seconds each LLM conversation line is shown |
| `CHAT_COOLDOWN_MIN` | `50` | Simulated minutes before the same pair talks again |
| `SCHEDULE_JITTER_MIN` | `15` | Per-day departure jitter (±minutes) for default schedules |
| `MEMORY_MAX_NODES` | `120` | Memories kept per resident |

</details>

## Changelog

Current version: **v0.6.0**. See the [full changelog](docs/CHANGES.md).

## Credits

- **Paper:** Joon Sung Park et al., [Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442), UIST '23 (arXiv 2304.03442).
- **Original code:** [joonspk-research/generative_agents](https://github.com/joonspk-research/generative_agents).
- **Smallville pixel art:** PixyMoon (background), LimeZu (interiors/furniture), ぴぽ / pipohi (characters).
- **Models:** [Qwen3-1.7B](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF), optional [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-GGUF), and [all-MiniLM-L6-v2](https://huggingface.co/Xenova/all-MiniLM-L6-v2).

## License

[Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attributions.

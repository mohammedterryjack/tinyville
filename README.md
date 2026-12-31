# Tinyville

Stanford's **Generative Agents (Smallville)** (Park et al., UIST '23) adapted to run **100% locally on an NVIDIA Jetson Orin Nano (8 GB, 15W)** with zero cloud APIs.

## Why It Runs Real-Time on 8 GB
Original Smallville makes ~15–25 GPT calls per agent per sim-hour. Tinyville cuts LLM load by >95% while keeping believable daily life, memories, reflections, and emergent information spread (including Isabella Rodriguez's Valentine's Day party at Hobbs Cafe):

| Cognitive step | Original Smallville | Tinyville (Jetson Orin Nano) |
| --- | --- | --- |
| Embeddings | OpenAI API | Local `all-MiniLM-L6-v2` int8 ONNX on CPU (~3 ms, cached) |
| Importance / Poignancy | 1 LLM call / memory | Deterministic heuristic scorer (salience + novelty) |
| Perception & Movement | Code (maze + A*) | Code (exact Smallville 140×100 maze + cached A*) |
| Daily & Hourly Plan | ~20–30 LLM calls / day | **1 structured JSON LLM call / agent / sim-day** + rule decomposition |
| Conversations | 8–12 LLM calls / chat | **1 structured JSON LLM call / chat** (3–4 turns + summary + shared event) |
| Reflection | Frequent multi-step | **≤1 short JSON LLM call / agent / sim-day** |
| Scheduling | Blocking | Non-blocking priority queue (`-np 2` slots, prompt caching, instant rule fallback) |

## Local LLM Stack
- **Model:** `Qwen3-1.7B-Q4_K_M.gguf` (1.11 GB, Apache-2.0) on `llama.cpp` CUDA (`b13584`, SM 8.7, Flash Attention + Q8_0 KV cache, thinking tokens disabled, GBNF JSON schema constrained).
- **Throughput on Orin Nano 8 GB:** ~39.4 tok/s generation, ~1,408 tok/s prefill, ~3.68 GB RAM headroom.
- **Embeddings:** `all-MiniLM-L6-v2` int8 ONNX (22 MB, CPU) + LRU cache.

## Running Locally
```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
PORT=8093 LLAMA_URL=http://127.0.0.1:8092 python3 app/server.py
```

## AdmiralOS / Jetson Deployment
- **Image:** `ghcr.io/mohammedterryjack/tinyville:jetson` (`linux/arm64`)
- **Port:** `8093` (health check: `GET /health`)
- **GPU:** `isolateDevices: false` (AdmiralOS automatically injects `libcuda.so.1` and GPU device nodes).

## Licence & Credits
Licensed under **Apache-2.0** (see `LICENSE` and `NOTICE`). Derived from [joonspk-research/generative_agents](https://github.com/joonspk-research/generative_agents) (Park et al., 2023). Smallville pixel-art credits: PixyMoon (background), LimeZu (interiors/furniture), ぴぽ / pipohi (characters).

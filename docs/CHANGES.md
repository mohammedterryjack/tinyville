# Tinyville changelog

[Back to README](../README.md)

**v0.6.0 (optional Qwen3-4B)**
- Choose the language model with `LLM_MODEL`: `1.7b` (default) or `4b`. Both Qwen3-1.7B Q4_K_M and the official Qwen3-4B Q4_K_M (Apache-2.0) are included in the image. An explicit `MODEL_PATH` overrides the choice.
- With the 4B, the per-call timeout defaults to 120 s instead of 45 s.
- In tests on a second machine's CPU, neither model had any of 10 residents plan to attend the party. The 4B was slower (about 13.8 s vs 5.6 s per call).
- Live run on the Jetson with 25 residents and the 1.7B, Monday morning to Tuesday 19:00: stable, with 0 restarts and 0 tick errors. News spread through conversations as in Stanford's original, but farther (party 22/25, mayor 14/25; Stanford 13/25 and 8/25). Only the host planned the party; Klaus and Tamara happened to be at Hobbs Cafe. In Stanford, 5 of 12 invited residents attended. About 58 LLM calls per sim-hour, 0.5% fail-safes.

**v0.5.2 (party attendance comes from planning)**
- Removed the separate RSVP call. As in Stanford's simulation, residents go to the party only if their own daily plan includes it.
- After a conversation, each resident saves a planning thought, which is retrieved for planning and replanning. A time-specific event later that day leads to replanning.
- Fixed cut-off text and placeholder activities; replies that repeat the other person's exact sentence are retried.

**v0.5.1**
- Fixed the midnight crash. Ticker errors are logged and the simulation continues.
- Conversations are generated one utterance at a time.

**v0.5.0**
- Removed template dialogue. Residents wait for the model, and the simulation clock slows while it works. Only Stanford's fail-safes remain after repeated invalid outputs.

**v0.4 to v0.4.3**
- The LLM took over conversations and decisions to talk, and residents learned news from conversations. Attendance was an explicit RSVP decision until v0.5.2.
- 25 residents became the default again. Disabled llama.cpp's host prompt cache to stop the Jetson container running out of memory.

**v0.1 to v0.3.1**
- First fully local version for the Jetson with a live web UI. Much of the work moved to code and embeddings for speed; later versions returned conversations and planning to the LLM.

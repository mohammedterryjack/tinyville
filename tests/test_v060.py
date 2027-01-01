"""v0.6.0: LLM_MODEL selects Qwen3-1.7B (default) or Qwen3-4B."""
import os
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "scripts" / "entrypoint.sh"


def run_entry(**env):
    e = dict(os.environ)
    for k in ("LLM_MODEL", "MODEL_PATH", "LLM_MODEL_NAME", "LLM_TIMEOUT_S"):
        e.pop(k, None)
    e.update({"START_LLAMA": "0"})
    e.update(env)
    script = ENTRY.read_text().replace("python3 /app/app/server.py", 'echo "$LLM_MODEL_NAME|$LLM_TIMEOUT_S|$MODEL_PATH"')
    return subprocess.run(["sh", "-c", script], env=e, capture_output=True, text=True)


class TestModelChoice(unittest.TestCase):
    def test_default_is_1_7b(self):
        out = run_entry().stdout
        self.assertIn("Qwen3-1.7B-Q4_K_M|45|/app/models/llm/Qwen3-1.7B-Q4_K_M.gguf", out)

    def test_4b_option_gets_longer_timeout(self):
        out = run_entry(LLM_MODEL="4b").stdout
        self.assertIn("Qwen3-4B-Q4_K_M|120|/app/models/llm/Qwen3-4B-Q4_K_M.gguf", out)

    def test_explicit_timeout_wins(self):
        out = run_entry(LLM_MODEL="4b", LLM_TIMEOUT_S="90").stdout
        self.assertIn("Qwen3-4B-Q4_K_M|90|", out)

    def test_unknown_model_fails(self):
        res = run_entry(LLM_MODEL="7b")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("unknown LLM_MODEL", res.stderr)

    def test_image_bakes_both_models_and_defaults_to_1_7b(self):
        docker = (ROOT / "Dockerfile.jetson").read_text()
        self.assertIn("Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf", docker)
        self.assertIn("Qwen3-1.7B-Q4_K_M.gguf", docker)
        self.assertIn("LLM_MODEL=1.7b", docker)
        self.assertIn("--cache-ram", ENTRY.read_text())


if __name__ == "__main__":
    unittest.main()

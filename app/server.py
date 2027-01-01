"""Tinyville HTTP server (stdlib ThreadingHTTPServer, port 8093)."""
from __future__ import annotations

import json
import mimetypes
import os
import signal
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

# Allow running both as python3 -m app.server and python3 /app/app/server.py
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VENDOR = ROOT / "vendor"
if VENDOR.is_dir() and str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

from app.simulation import TinyvilleSimulation

STATIC_DIR = Path(__file__).resolve().parent / "static"
DATA_DIR = Path(__file__).resolve().parent / "data"


class TinyvilleHandler(BaseHTTPRequestHandler):
    sim: TinyvilleSimulation  # set on class before serving

    def log_message(self, fmt: str, *args: object) -> None:
        if os.environ.get("QUIET_HTTP", "0") != "1":
            super().log_message(fmt, *args)

    def _send_json(self, data: object, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length", "0") or "0")
        if n <= 0 or n > 65536:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:
            return {}

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/health":
            llm_s = self.sim.llm.stats()
            self.sim.llm.check_health()
            llm_s["healthy"] = self.sim.llm.healthy
            llm_s.update(self.sim.plan_metrics())
            llm_s["conversations"] = dict(self.sim.conv_counts)
            llm_s["roles"] = self.sim.role_metrics()
            llm_s["legacy_diffusion"] = self.sim.legacy_diffusion
            conv_metrics = self.sim.llm_conversation_metrics()
            llm_s.update(conv_metrics)
            self._send_json({
                **conv_metrics,
                "status": "ok",
                "app": "tinyville",
                "version": "0.5.1",
                "sim_min": self.sim.sim_min,
                "day": self.sim._day() + 1,
                "speed": self.sim.speed,
                "effective_speed": round(self.sim.effective_speed(), 3),
                **self.sim.fallback_metrics(),
                "agent_count": self.sim.agent_count,
                "llm": llm_s,
                "spread": [{k: v for k, v in x.items() if k != "agents"} for x in self.sim.spread_metrics()],
                "perf": self.sim.perf_metrics(),
                "sim_errors": self.sim.ticker_metrics(),
                "llm_queue": {
                    "limit": self.sim.llm_queue_limit,
                    "deferred_submissions": self.sim.queue_deferred,
                },
                "memory": self.sim.memory_metrics(),
                "embedder": self.sim.embedder.backend,
            })
            return

        if path == "/api/state":
            if "compact=1" in (parsed.query or ""):
                self._send_json(self.sim.compact_state())
            else:
                self._send_json(self.sim.snapshot())
            return

        if path == "/api/meta":
            self._send_json({
                "width": self.sim.maze.width,
                "height": self.sim.maze.height,
                "tile_size": self.sim.maze.tile_size,
                "max_agents": len(self.sim.all_specs),
                "sectors": self.sim.maze.sector_labels(),
            })
            return

        if path.startswith("/api/agent/"):
            name = unquote(path[len("/api/agent/") :])
            detail = self.sim.agent_detail(name)
            if detail is None:
                self._send_json({"error": "not found"}, 404)
            else:
                self._send_json(detail)
            return

        # Static files
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        target = (STATIC_DIR / rel).resolve()
        if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return

        ctype, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".webp":
            ctype = "image/webp"
        raw = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(raw)))
        if rel.startswith("assets/"):
            self.send_header("Cache-Control", "public, max-age=86400")
        else:
            self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        body = self._read_json()

        if path == "/api/control":
            with self.sim._lock:
                if "paused" in body:
                    self.sim.paused = bool(body["paused"])
                if "speed" in body:
                    self.sim.speed = max(0.0, min(30.0, float(body["speed"])))
                if "agent_count" in body:
                    n = int(body["agent_count"])
                    if n != self.sim.agent_count:
                        self.sim.reset(n)
                if body.get("reset"):
                    self.sim.reset(self.sim.agent_count)
            self._send_json({"ok": True, "paused": self.sim.paused, "speed": self.sim.speed, "agent_count": self.sim.agent_count})
            return

        if path == "/api/whisper":
            res = self.sim.whisper(str(body.get("agent", "")), str(body.get("text", "")))
            self._send_json(res, 200 if res.get("ok") else 400)
            return

        if path == "/api/interview":
            res = self.sim.interview(str(body.get("agent", "")), str(body.get("question", "")))
            self._send_json(res, 200 if res.get("ok") else 400)
            return

        self._send_json({"error": "unknown endpoint"}, 404)


def run_server() -> None:
    port = int(os.environ.get("PORT", "8093"))
    host = os.environ.get("HOST", "0.0.0.0")
    sim = TinyvilleSimulation(DATA_DIR)
    if sim.llm.enabled:
        # Keep the web server available and hold the simulation until the model is ready.
        sim._waiting_for_model = True

        def wait_for_model() -> None:
            try:
                while not sim._stop:
                    if sim.llm.check_health():
                        break
                    time.sleep(1.0)
            finally:
                sim._waiting_for_model = False

        threading.Thread(target=wait_for_model, name="model-startup", daemon=True).start()
    sim.start_background_ticker()
    TinyvilleHandler.sim = sim

    httpd = ThreadingHTTPServer((host, port), TinyvilleHandler)
    print(f"Tinyville listening on http://{host}:{port} (agents={sim.agent_count}, embed={sim.embedder.backend}, llm={sim.llm.base_url})", flush=True)

    def _shutdown(_sig: int, _frame: object) -> None:
        sim.stop()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    try:
        httpd.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        sim.stop()
        httpd.server_close()


if __name__ == "__main__":
    run_server()

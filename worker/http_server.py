"""HTTP front end for Runware Serverless (or plain `docker run`).

GET /ready   503 until models are downloaded, ComfyUI is up and the warm-up job ran.
GET /health  500 if startup failed or ComfyUI died, so the platform replaces the worker.
POST /generate  body = the payload (Runware strips its {taskId, payload} envelope).
"""
import json
import os
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pipeline

PORT = int(os.environ.get("PORT", "8080"))
MAX_BODY = 20 * 1024 * 1024
STATE = {"ready": False, "error": None}


def _boot():
    try:
        pipeline.startup()
        STATE["ready"] = True
    except Exception as e:
        STATE["error"] = "%s: %s" % (type(e).__name__, e)
        traceback.print_exc()


class Handler(BaseHTTPRequestHandler):
    server_version = "WanWorker/1.0"

    def log_message(self, fmt, *args):
        if "/ready" not in self.path and "/health" not in self.path:
            super().log_message(fmt, *args)

    def _json(self, status, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        healthy = STATE["error"] is None and (not STATE["ready"] or pipeline.comfy_alive())
        if self.path == "/ready":
            ready = STATE["ready"] and healthy
            return self._json(200 if ready else 503, {"ready": ready})
        if self.path == "/health":
            return self._json(200 if healthy else 500, {"healthy": healthy, "error": STATE["error"]})
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path.rstrip("/") != "/generate":
            return self._json(404, {"error": "not found"})
        if not STATE["ready"]:
            return self._json(503, {"error": STATE["error"] or "worker is still starting"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BODY:
            return self._json(400, {"error": "body must be 1 byte to 20 MB of JSON"})
        try:
            payload = json.loads(self.rfile.read(length))
        except ValueError:
            return self._json(400, {"error": "body is not valid JSON"})
        try:
            self._json(200, pipeline.generate(payload))
        except ValueError as e:
            self._json(400, {"error": str(e)})
        except pipeline.JobError as e:
            self._json(422, {"error": str(e)})
        except Exception as e:
            traceback.print_exc()
            self._json(500, {"error": "%s: %s" % (type(e).__name__, e)})


def main():
    threading.Thread(target=_boot, daemon=True).start()
    pipeline.log("listening on :%d" % PORT)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()

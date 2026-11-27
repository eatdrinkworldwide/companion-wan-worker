"""Container entry point. Runs ../handler.py on Runpod (or with WORKER_MODE=runpod); otherwise serves HTTP."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

default_mode = "runpod" if os.environ.get("RUNPOD_ENDPOINT_ID") else "http"
if os.environ.get("WORKER_MODE", default_mode).lower() == "runpod":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import handler

    handler.main()
else:
    import http_server

    http_server.main()

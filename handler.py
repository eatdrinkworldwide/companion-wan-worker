"""Runpod Serverless entry point. Same pipeline as the HTTP server; Runpod passes the payload as job["input"]."""
import os
import sys
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker"))

import runpod  # noqa: E402

import pipeline  # noqa: E402


def handler(job):
    try:
        return pipeline.generate(job.get("input"))
    except (ValueError, pipeline.JobError) as e:
        return {"error": str(e)}
    except Exception as e:
        traceback.print_exc()
        return {"error": "%s: %s" % (type(e).__name__, e)}


def main():
    pipeline.startup()
    runpod.serverless.start({"handler": handler})


if __name__ == "__main__":
    main()

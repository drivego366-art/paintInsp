"""paint-api CLI — launch the FastAPI REST API server."""
from __future__ import annotations

import argparse


def main() -> None:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(prog="paint-api", description="Launch PaintInsp REST API")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reload", action="store_true")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    import uvicorn

    print(f"\n  🎨 PaintInsp AI API")
    print(f"  ─────────────────────────────────────────────")
    print(f"  API Docs  : http://{args.host}:{args.port}/docs")
    print(f"  Dashboard : http://{args.host}:{args.port}/dashboard")
    print(f"  Health    : http://{args.host}:{args.port}/health")
    print(f"  ─────────────────────────────────────────────\n")

    uvicorn.run(
        "paintinsp.api.app:app",
        host=args.host,
        port=args.port,
        workers=args.workers,
        reload=args.reload,
    )

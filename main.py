"""Entrypoint for Night Watch HTTP service."""

import asyncio
import os

from night_watch.server import run_server

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    asyncio.run(run_server(host="0.0.0.0", port=port))

"""Async HTTP server exposing GET /health and POST /decide."""

from __future__ import annotations

import json
import os
import signal
import asyncio
import tornado.web

from .engine import NightWatchCoordinator


class HealthHandler(tornado.web.RequestHandler):
    def get(self) -> None:
        self.set_status(200)
        self.set_header("Content-Type", "application/json")
        self.finish('{"status":"ok"}')


class DecideHandler(tornado.web.RequestHandler):
    def initialize(self, coordinator: NightWatchCoordinator) -> None:
        self.coordinator = coordinator

    async def post(self) -> None:
        status, body = await self.coordinator.handle_raw_decide(self.request.body)
        self.set_status(status)
        self.set_header("Content-Type", "application/json; charset=utf-8")
        self.finish(json.dumps(body, ensure_ascii=False))


def make_app(coordinator: NightWatchCoordinator | None = None) -> tornado.web.Application:
    coord = coordinator or NightWatchCoordinator()
    return tornado.web.Application(
        [
            (r"/health", HealthHandler),
            (r"/decide", DecideHandler, {"coordinator": coord}),
        ]
    )


async def run_server(host: str = "0.0.0.0", port: int | None = None) -> None:
    bind_port = port if port is not None else int(os.environ.get("PORT", "8000"))
    app = make_app()
    app.listen(bind_port, address=host)
    print(f"Night Watch listening on http://{host}:{bind_port}", flush=True)

    stop_event = asyncio.Event()

    def _stop(*_: object) -> None:
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _stop)
        except Exception:
            pass

    await stop_event.wait()

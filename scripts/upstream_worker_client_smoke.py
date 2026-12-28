#!/usr/bin/env python3
"""Exercise the worker HTTP API through the upstream enhancia WorkerClient.

Run with a Python environment that has the upstream enhancia dependencies
installed (for example ``../enhancia/.venv/bin/python``).
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


async def run_smoke() -> None:
    import httpx
    from enhancia_server.workers import WorkerClient, WorkerRejected, record_state

    from enhancia_flashvsrplus.api import make_server
    from enhancia_flashvsrplus.jobs import JobManager
    from tests.support import FakeConverter, make_config, make_mkv, wait_until

    with tempfile.TemporaryDirectory() as tmp:
        config = make_config(Path(tmp))
        mkv = make_mkv(config)
        gate = threading.Event()
        manager = JobManager(config, converter=FakeConverter(complete_event=gate))
        manager.start()
        server = make_server("127.0.0.1", 0, manager)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            async with httpx.AsyncClient() as http:
                client = WorkerClient(http)
                assert await client.health(base)
                job1 = await client.submit(base, {
                    "input": str(mkv),
                    "output": str(Path(config.output_dir) / "one.mkv"),
                    "options": {"mode": "4x-3x"},
                })
                wait_until(
                    lambda: manager.get_job(job1["id"])["state"] == "running"
                )
                suspended = await client.suspend_job(base, job1["id"])
                assert suspended is not None
                assert record_state(suspended) == "suspended", suspended
                assert (await client.get_job(base, job1["id"]))["state"] == "suspended"

                try:
                    await client.suspend_job(base, job1["id"])
                except WorkerRejected as exc:
                    assert exc.status_code == 409, exc.status_code
                else:
                    raise AssertionError("duplicate suspend unexpectedly accepted")

                job2 = await client.submit(base, {
                    "input": str(mkv),
                    "output": str(Path(config.output_dir) / "two.mkv"),
                    "options": {"mode": "4x-3x"},
                })
                wait_until(
                    lambda: manager.get_job(job2["id"])["state"] == "running"
                )
                try:
                    await client.resume_job(base, job1["id"])
                except WorkerRejected as exc:
                    assert exc.status_code == 409, exc.status_code
                else:
                    raise AssertionError("resume while busy unexpectedly accepted")

                cancelled2 = await client.cancel_job(base, job2["id"])
                assert cancelled2 is not None
                assert record_state(cancelled2) == "cancelled"
                resumed = await client.resume_job(base, job1["id"])
                assert resumed is not None
                assert record_state(resumed) == "running", resumed
                suspended_again = await client.suspend_job(base, job1["id"])
                assert suspended_again["state"] == "suspended"
                cancelled = await client.cancel_job(base, job1["id"])
                assert cancelled is not None
                assert record_state(cancelled) == "cancelled"
                assert not manager.store.checkpoint_dir(job1["id"]).exists()
                print("UPSTREAM WORKERCLIENT SMOKE: OK")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)
            manager.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--enhancia-root",
        type=Path,
        default=ROOT.parent / "enhancia",
        help="path to the upstream enhancia repository",
    )
    args = parser.parse_args(argv)
    enhancia_root = args.enhancia_root.resolve()
    if not (enhancia_root / "enhancia_server").is_dir():
        parser.error(f"enhancia_server not found under {enhancia_root}")
    sys.path.insert(0, str(enhancia_root))
    sys.path.insert(0, str(ROOT))
    asyncio.run(run_smoke())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

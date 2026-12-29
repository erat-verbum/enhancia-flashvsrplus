"""Single-worker job manager: FIFO queue, pause/suspend/resume/cancel, crash recovery."""
from __future__ import annotations

import sys
import threading

from .config import Config
from .control import JobControl
from .converter import RunOutcome, run_conversion_isolated
from .errors import ConflictError, NotFoundError
from .jobspec import resolve_submission
from .store import JobStore


class JobManager:
    """Owns the job store, one worker thread and the active job's control flags."""

    def __init__(self, config: Config, store: JobStore | None = None, converter=None):
        self.config = config
        self.store = store or JobStore(config)
        self.converter = converter or run_conversion_isolated
        self._cond = threading.Condition(threading.RLock())
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._active_control: JobControl | None = None
        self._active_job_id: str | None = None
        self._store_closed = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        self.store.cleanup_orphaned_files()
        with self._cond:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._loop, name="flashvsrplus-worker", daemon=True
            )
            self._thread.start()

    def shutdown(self, timeout: float = 30.0) -> None:
        with self._cond:
            self._stop_event.set()
            if self._active_control is not None:
                self._active_control.request_shutdown()
            self._cond.notify_all()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def close(self) -> None:
        self.shutdown()
        thread = self._thread
        if thread is not None and thread.is_alive():
            # Never close SQLite while the worker thread can still use it.
            return
        if not self._store_closed:
            self._store_closed = True
            self.store.close()

    def healthy(self) -> bool:
        if self._stop_event.is_set():
            return False
        thread = self._thread
        if thread is None or not thread.is_alive():
            return False
        return self.store.ping()

    # ------------------------------------------------------------------
    # API operations
    # ------------------------------------------------------------------
    def submit(self, payload: dict) -> dict:
        with self._cond:
            resolve_submission(payload, self.config, check_existing=True)
            record = self.store.create_job(payload)
            self._cond.notify_all()
            return record

    def list_jobs(self) -> list[dict]:
        with self._cond:
            return self.store.list_jobs()

    def get_job(self, job_id: str) -> dict:
        with self._cond:
            return self.store.get_job(job_id)

    def _control_for_running_locked(self, job_id: str) -> JobControl:
        """Wait briefly for the worker loop to attach a control object to a running job."""
        while self._active_control is None or self._active_job_id != job_id:
            job = self.store.get_job(job_id)
            if job["state"] != "running":
                raise ConflictError(
                    f"job {job_id} is {job['state']}; only running jobs can be controlled"
                )
            if (
                self._stop_event.is_set()
                or self._thread is None
                or not self._thread.is_alive()
            ):
                raise ConflictError(f"worker is not controlling job {job_id}")
            self._cond.wait(timeout=0.05)
        return self._active_control

    def _yield_running(self, job_id: str, action: str, target_state: str) -> dict:
        with self._cond:
            job = self.store.get_job(job_id)
            if job["state"] != "running":
                raise ConflictError(
                    f"job {job_id} is {job['state']}; "
                    f"only running jobs can be {target_state}"
                )
            control = self._control_for_running_locked(job_id)
            getattr(control, f"request_{action}")()
            while job["state"] == "running":
                if self._stop_event.is_set() and (
                    self._active_control is None or self._active_job_id != job_id
                ):
                    raise ConflictError(
                        f"worker shut down before job {job_id} could be {target_state}"
                    )
                self._cond.wait(timeout=0.1)
                try:
                    job = self.store.get_job(job_id)
                except NotFoundError as exc:
                    raise ConflictError(
                        f"job {job_id} was deleted before it could be {target_state}"
                    ) from exc
            if job["state"] != target_state:
                raise ConflictError(
                    f"job {job_id} became {job['state']} "
                    f"before it could be {target_state}"
                )
            return job

    def pause(self, job_id: str) -> dict:
        return self._yield_running(job_id, "pause", "paused")

    def suspend(self, job_id: str) -> dict:
        return self._yield_running(job_id, "suspend", "suspended")

    def resume(self, job_id: str) -> dict:
        with self._cond:
            job = self.store.get_job(job_id)
            if self._stop_event.is_set():
                raise ConflictError("worker is shutting down")
            if job["state"] == "paused":
                record = self.store.resume_paused(job_id)
            elif job["state"] == "suspended":
                if self.store.has_slot_holder(exclude_job_id=job_id):
                    raise ConflictError("worker slot is busy; cannot resume job")
                record = self.store.resume_suspended(job_id)
            else:
                raise ConflictError(
                    f"job {job_id} is {job['state']}; "
                    "only paused or suspended jobs can be resumed"
                )
            self._cond.notify_all()
            return record

    def cancel(self, job_id: str) -> dict:
        with self._cond:
            job = self.store.get_job(job_id)
            if job["state"] in ("queued", "paused", "suspended"):
                record = self.store.cancel_job(job_id)
                self.store.cleanup_job_files(job_id)
                self._cond.notify_all()
                return record
            if job["state"] != "running":
                raise ConflictError(
                    f"job {job_id} is {job['state']}; only active jobs can be cancelled"
                )
            if self._active_control is None or self._active_job_id != job_id:
                if self._stop_event.is_set() or not (
                    self._thread is not None and self._thread.is_alive()
                ):
                    record = self.store.cancel_job(job_id)
                    self.store.cleanup_job_files(job_id)
                    self._cond.notify_all()
                    return record
            control = self._control_for_running_locked(job_id)
            control.request_cancel()
            while job["state"] == "running":
                self._cond.wait(timeout=0.1)
                try:
                    job = self.store.get_job(job_id)
                except NotFoundError as exc:
                    raise ConflictError(
                        f"job {job_id} was deleted before it could be cancelled"
                    ) from exc
            if job["state"] != "cancelled":
                raise ConflictError(
                    f"job {job_id} became {job['state']} before it could be cancelled"
                )
            return job

    def delete(self, job_id: str) -> None:
        with self._cond:
            self.store.delete_job(job_id)
            self.store.cleanup_job_files(job_id)
            self._cond.notify_all()

    # ------------------------------------------------------------------
    # Worker loop
    # ------------------------------------------------------------------
    @staticmethod
    def _report_worker_error(context: str, exc: BaseException) -> None:
        print(
            f"worker error during {context}: {exc}", file=sys.stderr, flush=True
        )

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            job = None
            control = None
            try:
                with self._cond:
                    if self._stop_event.is_set():
                        break
                    running = self.store.first_in_states(("running",))
                    if running is not None:
                        job = running
                        control = JobControl()
                        self.store.clear_eta(running["id"])
                    elif not self.store.has_state("paused"):
                        queued = self.store.first_in_states(("queued",))
                        if queued is not None:
                            try:
                                job = self.store.claim_queued(queued["id"])
                            except (ConflictError, NotFoundError):
                                continue
                            control = JobControl()
                    if job is not None and control is not None:
                        self._active_control = control
                        self._active_job_id = job["id"]
                        self._cond.notify_all()
            except Exception as exc:  # noqa: BLE001
                self._report_worker_error("queue selection", exc)
                self._idle_wait()
                continue

            if job is None or control is None:
                self._idle_wait()
                continue

            job_id = job["id"]

            def on_progress(percent: int, eta_seconds: int | None, jid=job_id) -> None:
                self.store.update_progress(jid, percent, eta_seconds)

            outcome = None
            error: Exception | None = None
            try:
                outcome = self.converter(
                    job_id,
                    job["parameters"],
                    self.config,
                    control,
                    on_progress,
                )
            except Exception as exc:  # noqa: BLE001
                error = exc

            with self._cond:
                try:
                    state = self.store.get_job(job_id)["state"]
                    completed = (
                        outcome == RunOutcome.COMPLETED
                        or getattr(outcome, "value", None) == "completed"
                    )
                    if completed:
                        if state == "running":
                            self.store.complete_running(job_id)
                        self.store.cleanup_job_files(job_id)
                    elif control.cancel_requested:
                        if state == "running":
                            self.store.cancel_job(job_id)
                        self.store.cleanup_job_files(job_id)
                    elif error is not None:
                        if state == "running":
                            self.store.fail_running(job_id, str(error))
                        self.store.cleanup_job_files(job_id)
                    elif control.shutdown_requested or self._stop_event.is_set():
                        # Leave state running: next start resumes from checkpoints.
                        self.store.cleanup_work_files(job_id)
                    elif control.pause_requested:
                        if state == "running":
                            self.store.pause_running(job_id)
                        self.store.cleanup_work_files(job_id)
                    elif control.suspend_requested:
                        if state == "running":
                            self.store.suspend_running(job_id)
                        self.store.cleanup_work_files(job_id)
                    else:
                        if state == "running":
                            self.store.fail_running(
                                job_id, "conversion stopped unexpectedly"
                            )
                        self.store.cleanup_job_files(job_id)
                except Exception as exc:  # noqa: BLE001
                    self._report_worker_error(f"finalize {job_id}", exc)
                    try:
                        if self.store.get_job(job_id)["state"] == "running":
                            self.store.fail_running(job_id, str(exc))
                            self.store.cleanup_job_files(job_id)
                    except Exception:
                        pass
                finally:
                    self._active_control = None
                    self._active_job_id = None
                    self._cond.notify_all()

    def _idle_wait(self) -> None:
        with self._cond:
            if not self._stop_event.is_set():
                self._cond.wait(timeout=0.25)

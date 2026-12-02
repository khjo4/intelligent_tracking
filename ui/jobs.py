"""Non-serializable processors are kept outside Streamlit session state.

Closed browser sessions and idle jobs release their captures, writers, and
CSV handles. A TTL covers sessions that never reach a disconnect callback,
and a shutdown hook covers sessions Streamlit has already dropped.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from config import JOB_IDLE_TTL_SECONDS

logger = logging.getLogger(__name__)

_LOCK = threading.RLock()
_JOBS: dict[str, "_JobEntry"] = {}
_HOOKED_SESSIONS: set[str] = set()
_SWEEPER_STARTED = False
_SWEEP_INTERVAL_SECONDS = 30.0


class _JobEntry:
    def __init__(self, job: object) -> None:
        self.job = job
        self.touched = time.monotonic()


def session_key() -> str:
    """Return the current Streamlit session id, or a local fallback."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        context = get_script_run_ctx()
        if context is not None and getattr(context, "session_id", None):
            return str(context.session_id)
    except (ImportError, AttributeError, RuntimeError):
        logger.debug("streamlit session id is unavailable", exc_info=True)
    return "default"


def _close_quietly(job: object | None) -> None:
    if job is None:
        return
    try:
        close = getattr(job, "close", None)
        if close is not None:
            close()
    except (OSError, RuntimeError, ValueError):
        logger.debug("job close failed", exc_info=True)


def _active_session_ids() -> set[str] | None:
    """Return live Streamlit session ids, or None when the runtime is absent."""
    try:
        from streamlit.runtime.runtime import Runtime

        if not Runtime.exists():
            return None
        manager = getattr(Runtime.instance(), "_session_mgr", None)
        if manager is None or not hasattr(manager, "list_active_sessions"):
            return None
        active: set[str] = set()
        for info in manager.list_active_sessions():
            session = getattr(info, "session", None)
            identifier = getattr(session, "id", None)
            if identifier:
                active.add(str(identifier))
        return active
    except (ImportError, AttributeError, RuntimeError):
        logger.debug("active session list is unavailable", exc_info=True)
        return None


def _install_shutdown_hook(key: str) -> None:
    """Release this session's job when Streamlit shuts the session down."""
    if key == "default":
        return
    with _LOCK:
        if key in _HOOKED_SESSIONS:
            return
    try:
        from streamlit.runtime.runtime import Runtime

        if not Runtime.exists():
            return
        manager = getattr(Runtime.instance(), "_session_mgr", None)
        if manager is None or not hasattr(manager, "get_session_info"):
            return
        info = manager.get_session_info(key)
        session = getattr(info, "session", None)
        if session is None or getattr(session, "_it_job_hook", False):
            with _LOCK:
                _HOOKED_SESSIONS.add(key)
            return
        original = session.shutdown

        def _shutdown() -> None:
            release_session(key)
            return original()

        session.shutdown = _shutdown  # type: ignore[method-assign]
        session._it_job_hook = True
        with _LOCK:
            _HOOKED_SESSIONS.add(key)
    except (ImportError, AttributeError, RuntimeError):
        logger.debug("could not install the session shutdown hook", exc_info=True)


def _ensure_sweeper() -> None:
    global _SWEEPER_STARTED
    with _LOCK:
        if _SWEEPER_STARTED:
            return
        _SWEEPER_STARTED = True

    def _loop() -> None:
        while True:
            time.sleep(_SWEEP_INTERVAL_SECONDS)
            try:
                cleanup_stale_jobs()
            except (OSError, RuntimeError, ValueError):
                logger.debug("stale job sweep failed", exc_info=True)

    thread = threading.Thread(target=_loop, name="job-sweeper", daemon=True)
    thread.start()


def protected_output_paths() -> set[Path]:
    """Paths a live job still has open. Retention must leave these in place."""
    with _LOCK:
        entries = list(_JOBS.values())
    paths: set[Path] = set()
    for entry in entries:
        job = entry.job
        for attr in ("output_video", "detections_csv", "counts_csv", "snapshot_path", "heatmap_path"):
            value = getattr(job, attr, None)
            if not value:
                continue
            candidate = Path(str(value))
            if candidate.exists():
                paths.add(candidate.resolve())
        source = getattr(job, "source", None)
        if isinstance(source, (str, Path)):
            candidate = Path(str(source))
            try:
                if candidate.suffix and candidate.is_file():
                    paths.add(candidate.resolve())
            except OSError:
                continue
    return paths


def cleanup_stale_jobs(ttl: float | None = None) -> int:
    """Close jobs that went idle or whose Streamlit session is already gone."""
    limit = JOB_IDLE_TTL_SECONDS if ttl is None else float(ttl)
    now = time.monotonic()
    active = _active_session_ids()
    current = session_key()
    stale: list[object] = []
    with _LOCK:
        for key, entry in list(_JOBS.items()):
            idle = now - entry.touched > limit
            disconnected = (
                active is not None
                and key not in {"default", current}
                and key not in active
            )
            if not idle and not disconnected:
                continue
            _JOBS.pop(key, None)
            stale.append(entry.job)
    for job in stale:
        _close_quietly(job)
    if stale:
        _retain_storage()
    return len(stale)


def _retain_storage() -> None:
    try:
        from modules.video_processor import enforce_storage_limits

        enforce_storage_limits(protected_output_paths())
    except (OSError, RuntimeError, ValueError):
        logger.debug("storage retention failed", exc_info=True)


def release_session(key: str) -> None:
    """Close and forget the processor stored for one session id."""
    with _LOCK:
        entry = _JOBS.pop(key, None)
    if entry is not None:
        _close_quietly(entry.job)


def get_job():
    """Return the active processor for this session, if any."""
    cleanup_stale_jobs()
    key = session_key()
    _install_shutdown_hook(key)
    with _LOCK:
        entry = _JOBS.get(key)
        if entry is None:
            return None
        entry.touched = time.monotonic()
        return entry.job


def set_job(job) -> None:
    """Replace the active processor and close the previous one."""
    _ensure_sweeper()
    cleanup_stale_jobs()
    key = session_key()
    _install_shutdown_hook(key)
    with _LOCK:
        previous = _JOBS.get(key)
        _JOBS[key] = _JobEntry(job)
    if previous is not None and previous.job is not job:
        _close_quietly(previous.job)


def clear_job():
    """Close and forget the active processor."""
    key = session_key()
    with _LOCK:
        entry = _JOBS.pop(key, None)
    job = None if entry is None else entry.job
    _close_quietly(job)
    _retain_storage()
    return job


def reset_jobs_for_tests() -> None:
    """Close every registered job. Used by unit tests to avoid cross-talk."""
    with _LOCK:
        entries = list(_JOBS.values())
        _JOBS.clear()
    for entry in entries:
        _close_quietly(entry.job)

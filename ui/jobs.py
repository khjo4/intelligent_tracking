"""Non-serializable processors are kept outside Streamlit session state."""

from __future__ import annotations

_JOBS: dict[str, object] = {}


def session_key() -> str:
    """Return the current Streamlit session id, or a local fallback."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        context = get_script_run_ctx()
        if context is not None and context.session_id:
            return context.session_id
    except Exception:
        pass
    return "default"


def get_job():
    """Return the active processor for this session, if any."""
    return _JOBS.get(session_key())


def set_job(job) -> None:
    """Replace the active processor and close the previous one."""
    key = session_key()
    previous = _JOBS.get(key)
    if previous is not None and previous is not job:
        try:
            previous.close()
        except Exception:
            pass
    _JOBS[key] = job


def clear_job():
    """Close and forget the active processor."""
    job = _JOBS.pop(session_key(), None)
    if job is not None:
        try:
            job.close()
        except Exception:
            pass
    return job

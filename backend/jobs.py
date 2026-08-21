"""In-memory background job runner for long-lived FL experiments.

The FL scenarios (multi-round training over MNIST/FEMNIST) take tens of
seconds to a couple of minutes -- too slow for a synchronous HTTP request
to feel live in a browser. Jobs run on a background thread; the frontend
polls GET /api/fl/jobs/{id} for incremental progress (per-round rows are
appended to `rows` as they complete, not just at the end).
"""

import threading
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class Job:
    id: str
    kind: str
    status: str = "running"  # running | done | error
    rows: List[Dict[str, Any]] = field(default_factory=list)
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class JobManager:
    def __init__(self):
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()

    def start(self, kind: str, target: Callable[[Job], Any]) -> str:
        job_id = str(uuid.uuid4())
        job = Job(id=job_id, kind=kind)
        with self._lock:
            self._jobs[job_id] = job

        def run():
            try:
                result = target(job)
                job.result = result
                job.status = "done"
            except Exception as exc:  # noqa: BLE001 -- surface to the UI
                job.error = f"{exc}\n{traceback.format_exc()}"
                job.status = "error"

        threading.Thread(target=run, daemon=True).start()
        return job_id

    def get(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def list(self) -> List[Job]:
        return list(self._jobs.values())


jobs = JobManager()

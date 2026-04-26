import uuid

# In-memory job store
_jobs: dict = {}


def create_job() -> str:
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {
        "status": "pending",
        "step": None,
        "result": None,
        "base_beats": None,
        "drums_wav": None,
    }
    return job_id


def get_job(job_id: str) -> dict | None:
    return _jobs.get(job_id)


def set_job_step(job_id: str, step: str):
    _jobs[job_id]["status"] = "processing"
    _jobs[job_id]["step"] = step


def set_job_done(job_id: str, result: dict, drums_wav: bytes):
    _jobs[job_id]["status"] = "done"
    _jobs[job_id]["step"] = None
    _jobs[job_id]["result"] = result
    _jobs[job_id]["base_beats"] = [b["time"] for b in result["beats"]]
    _jobs[job_id]["drums_wav"] = drums_wav


def set_job_error(job_id: str, message: str):
    _jobs[job_id]["status"] = "error"
    _jobs[job_id]["error"] = message


def get_drums(job_id: str) -> bytes | None:
    job = _jobs.get(job_id)
    return job["drums_wav"] if job else None


def apply_shift(job_id: str, shift: int) -> dict | None:
    job = _jobs.get(job_id)
    if not job or job["status"] != "done":
        return None

    base_times = job["base_beats"]
    n = len(base_times)
    shift = shift % 8

    beats = [
        {
            "time": base_times[i],
            "count": ((i - shift) % 8) + 1,
            "confidence": job["result"]["beats"][i]["confidence"],
        }
        for i in range(n)
    ]

    updated = {"bpm": job["result"]["bpm"], "beats": beats, "raw_beats": job["result"].get("raw_beats", [])}
    job["result"] = updated
    return updated

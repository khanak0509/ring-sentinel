import json
import datetime
from pathlib import Path
from typing import Any, Dict


AUDIT_LOG_PATH = Path("audit_log.jsonl")


def append_audit_entry(
    request_payload: Dict[str, Any],
    response_payload: Dict[str, Any],
    log_path: Path = AUDIT_LOG_PATH,
):
    entry = {
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "request": request_payload,
        "response": response_payload,
    }
    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")

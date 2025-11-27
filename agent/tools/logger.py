import json
from datetime import datetime


class TraceLogger:
    def __init__(self, path: str):
        self.path = path
        self.f = open(self.path, 'a', encoding='utf-8')


    def log(self, record: dict):
        """Append a JSON record to the trace log."""
        rec = dict(record)
        rec['timestamp'] = datetime.utcnow().isoformat()
        self.f.write(json.dumps(rec, default=str) + "\n")
        self.f.flush()
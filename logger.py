import json
from pathlib import Path
from datetime import datetime,timezone

def log_event(path,event):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as f:
        f.write(json.dumps({'timestamp':datetime.now(timezone.utc).isoformat(),**event})+'\n')

def read_logs(path):
    path=Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []

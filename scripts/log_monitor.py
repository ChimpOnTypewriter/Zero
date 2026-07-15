import json

from zero.config import path
LOG_PATH = path("paths.events")


with open(LOG_PATH) as f:
    data = [json.loads(line) for line in f.readlines()]

for line in data:
    event_type = line["event_type"]
    source = line.get("event_source","null")
    logged_at = line["logged_at"]
    print(f"{logged_at} ---- {event_type} ---- {source}")

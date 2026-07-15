import json

from zero.config import path
EVENT_PATH = path("paths.events")

with open(EVENT_PATH) as f:
    data = f.readlines()
events = [json.loads(d) for d in data]
print(events[0]["payload"].keys())
weird = []

for e in events:
    alert = False
    faces = e["payload"].get("faces",False)
    if faces:
        for face in faces:
            if "face_crop_artifact_id" not in faces[face]["metadata"]:
                alert = True
    if alert == faces:
        weird.append(e)
weird_count = len(weird)
events_count = len(events)

print(f"{weird_count} weird events found out of {events_count}")
for y in weird[:2]:
    print(json.dumps(y,indent=4))

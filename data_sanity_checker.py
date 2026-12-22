import json

path = "custom_personas.jsonl"
bad = []

with open(path, "r", encoding="utf-8") as f:
    for i, line in enumerate(f, 1):
        if not line.strip():
            bad.append((i, "blank line"))
            continue
        try:
            obj = json.loads(line)
            msgs = obj.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 2:
                bad.append((i, "messages must be a list with >= 2 turns"))
        except Exception as e:
            bad.append((i, str(e)))

print(f"Bad rows: {len(bad)}")
for row in bad[:10]:
    print(row)

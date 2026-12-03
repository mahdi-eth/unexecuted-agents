import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = tuple(f"{i:03b}" for i in range(8))


def dump(path, obj):
    content = json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Frozen file differs: {path.name}")
        return
    path.write_text(content, encoding="utf-8")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())

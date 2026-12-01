# agent/store.py

from uuid import uuid4

OBJECT_STORE = {}


def put_object(data, object_type: str, source: str) -> str:
    key = f"obj_{uuid4().hex[:12]}"

    OBJECT_STORE[key] = {
        "type": object_type,
        "source": source,
        "data": data,
    }

    return key


def get_object(key: str) -> dict:
    if key not in OBJECT_STORE:
        raise KeyError(f"Object not found: {key}")

    return OBJECT_STORE[key]


def clear_store():
    OBJECT_STORE.clear()
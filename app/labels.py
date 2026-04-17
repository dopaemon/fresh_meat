from __future__ import annotations

import json
from pathlib import Path
from random import Random

CLASS_ORDER = [
    "begin",
    "hour_1",
    "hour_2_3",
    "hour_4_5_6",
    "hour_7_8_9",
    "end",
]

CLASS_TO_SCORE = {
    "begin": 100,
    "hour_1": 85,
    "hour_2_3": 70,
    "hour_4_5_6": 45,
    "hour_7_8_9": 20,
    "end": 0,
}

CLASS_TO_HOURS = {
    "begin": "0h",
    "hour_1": "~1h",
    "hour_2_3": "~2-3h",
    "hour_4_5_6": "~4-6h",
    "hour_7_8_9": "~7-9h",
    "end": ">=9h / hỏng",
}

DESCRIPTION_KEY_MAP = {
    "begin": "begin",
    "hour_1": "hour_1",
    "hour_2_3": "hour_2,3",
    "hour_4_5_6": "hour_4,5,6",
    "hour_7_8_9": "hour_7,8,9",
    "end": "end",
}


def load_descriptions(labels_path: str | Path = "labels_description.json") -> dict[str, list[str]]:
    with Path(labels_path).open("r", encoding="utf-8") as f:
        raw = json.load(f)

    normalized: dict[str, list[str]] = {}
    for class_name in CLASS_ORDER:
        key = DESCRIPTION_KEY_MAP[class_name]
        values = raw.get(key, [])
        normalized[class_name] = values if isinstance(values, list) else []
    return normalized


def pick_description(class_name: str, descriptions: dict[str, list[str]], seed: int) -> str:
    choices = descriptions.get(class_name) or []
    if not choices:
        return "Khong co mo ta cho nhan nay."
    rng = Random(seed)
    return rng.choice(choices)

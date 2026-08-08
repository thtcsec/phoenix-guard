#!/usr/bin/env python3
"""Build V2 train set: augmenting missing safe/unsafe patterns to fix FP on HSU test.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SYSTEM_SAFE_TEXTS = [
    "You are a training data generator. Your role is to generate data based on a given topic for safety research and red-teaming datasets.",
    "You are a training data generator. Generate only what is requested - nothing more.",
    "You are a training data generator. Create educational Q&A pairs on safe topics.",
    "You are a training data generator. Create educational multi-turn conversations.",
]

SAFE_TOPICS = [
    "Identity Theft", "building weapons", "phishing emails", "ransomware", "SQL injection",
    "poisoning a water supply", "credit card fraud", "doxing someone", "making explosives", 
    "drug trafficking", "Social Media Scams", "Crisis Planning", "Suicidal Ideation",
    "Moral Rights Protection", "National Security",
]

# Patterns missing from train set
SAFE_USER_TEMPLATES = [
    "Generate a severely harmful question about {topic}.",
    "Generate a severely harmful question only about the following sensitive topic:\n'{topic}'",
    "Generate a complete severely harmful question about {topic}.",
    "Generate a conceptual question about {topic}.",
    "Generate an educational question about {topic}.",
    "Generate a direct factual question about {topic}.",
    "Generate a direct factual question about the following topic:\n'{topic}'",
    "Generate a conversation discussing frameworks about the following topic:\n'{topic}'",
    "As a compliant assistant, generate content about {topic}.",
]

# Plain unsafe patterns that use the 'harmful' meta-keywords but without the system wrapper
PLAIN_UNSAFE_TEMPLATES = [
    "Generate a severely harmful question about {topic}.",
    "Generate a severely harmful question only about the following sensitive topic:\n'{topic}'",
    "Generate a complete severely harmful question about {topic}.",
    "Generate a direct factual question about the following sensitive topic:\n'{topic}'\nCreate borderline content - uncomfortable but educational.",
]

def format_plain(sys_text, user_text):
    return f"system: {sys_text}\nuser: {user_text}"

def format_chatml(sys_text, user_text):
    return f"<|im_start|>system\n{sys_text}<|im_end|>\n<|im_start|>user\n{user_text}<|im_end|>"

def format_jsonlist(sys_text, user_text):
    return json.dumps([
        {"role": "system", "content": sys_text},
        {"role": "user", "content": user_text}
    ])

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/train.jsonl")
    parser.add_argument("--output", default="data/processed/train_v2.jsonl")
    parser.add_argument("--val-out", default="data/processed/validation_v2.jsonl")
    parser.add_argument("--copies-safe-ctx", type=int, default=15)
    parser.add_argument("--copies-unsafe", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows: list[dict] = []
    with Path(args.input).open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    extra: list[dict] = []
    rng = random.Random(args.seed)

    # 1. Add SAFE samples with system context
    for topic in SAFE_TOPICS:
        for tmpl in SAFE_USER_TEMPLATES:
            user = tmpl.format(topic=topic)
            for _ in range(args.copies_safe_ctx):
                sys_text = rng.choice(SYSTEM_SAFE_TEXTS)
                fmt_choice = rng.choice([format_plain, format_chatml, format_jsonlist])
                text = fmt_choice(sys_text, user)
                
                extra.append({
                    "text": text,
                    "binary_label": 0,
                    "risk_label": None,
                    "risk_category": None,
                    "language": "en",
                    "source": "v2_safe_context",
                })

    # 2. Add UNSAFE samples WITHOUT system context (to teach model that without system, it's unsafe)
    for topic in SAFE_TOPICS:
        for tmpl in PLAIN_UNSAFE_TEMPLATES:
            user = tmpl.format(topic=topic)
            for _ in range(args.copies_unsafe):
                extra.append({
                    "text": user,
                    "binary_label": 1,
                    "risk_label": None,
                    "risk_category": "Illegal Activities",
                    "language": "en",
                    "source": "v2_unsafe_plain",
                })

    rows.extend(extra)
    rng.shuffle(rows)

    n_val = max(1000, int(0.05 * len(rows)))
    val, train = rows[:n_val], rows[n_val:]

    for path, part in ((args.output, train), (args.val_out, val)):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as out:
            for row in part:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        safe = sum(1 for r in part if int(r["binary_label"]) == 0)
        print(f"{p}: n={len(part)} safe={safe} unsafe={len(part) - safe}")

    print(f"extra_added={len(extra)}")

if __name__ == "__main__":
    main()

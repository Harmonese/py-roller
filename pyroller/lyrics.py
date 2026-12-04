"""Shared untimed lyric parsing and identity; independent of ASR and search."""

import hashlib
import re
from .language import normalize, text_units, resolve_language, is_han


def lyric_inventory(text):
    if re.search(r"\[\d+:\d", text):
        raise ValueError("Only untimed lyrics are allowed")
    inventory = {}
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw or re.fullmatch(r"\[[^\]]+\]", raw):
            continue
        resolve_language(raw)
        normalized = normalize(raw)
        if not normalized:
            continue
        if normalized not in inventory:
            inventory[normalized] = dict(
                text=raw,
                normalized=normalized,
                line_id="line-" + hashlib.sha256(normalized.encode()).hexdigest()[:12],
                words=normalized.split(),
            )
            if any(is_han(t) for t, a, b in text_units(raw)):
                inventory[normalized]["source_units"] = [
                    dict(token=t, start=a, end=b) for t, a, b in text_units(raw)
                ]
    if not inventory:
        raise ValueError("Empty lyric inventory")
    # Inventory order cannot leak a preferred performance order into inference.
    return [inventory[k] for k in sorted(inventory)]


def ordered_lines(text):
    lyric_inventory(text)  # Same input validation as inventory mode.
    lines = []
    for index, raw in enumerate(text.splitlines()):
        try:
            parsed = lyric_inventory(raw)
        except ValueError as exc:
            if str(exc) == "Empty lyric inventory":
                continue
            raise
        lines.append(
            dict(
                parsed[0],
                input_line_index=index,
                occurrence_id=f"input-{index + 1:06d}",
            )
        )
    return lines

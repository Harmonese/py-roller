"""Compact CTC evidence with stable source IDs and exact frame provenance."""

import numpy as np
from .codec import encode_units

POLICY = "ctc-runs-top3-frame-table-v1"


def evidence_table(logp, vocabulary):
    if logp.ndim != 2 or not len(logp) or not np.isfinite(logp).all():
        raise ValueError("Invalid CTC evidence")
    inv = {v: k for k, v in vocabulary.items() if k != "<pad>"}
    blank = vocabulary["<pad>"]
    inv[blank] = "_"
    if set(range(logp.shape[1])) - inv.keys():
        raise ValueError(
            "LLM decoding requires the full CTC vocabulary, not projected evidence"
        )
    ids = logp.argmax(axis=1)
    boundaries = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    records = []
    lines = ["id|start_frame|end_frame|label|p|alternatives(label:p)"]
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        label = int(ids[a])
        if label == blank:
            continue
        peak = int(a + logp[a:b, label].argmax())
        top = np.argsort(logp[peak])[-3:][::-1]
        index = len(records)
        records.append(
            dict(id=index, start_frame=int(a), end_frame=int(b), label=label)
        )
        alternatives = ",".join(
            f"{inv[int(j)]}:{np.exp(logp[peak, j]):.2g}" for j in top if j != label
        )
        lines.append(
            f"{index}|{a}|{b}|{inv[label]}|{np.exp(logp[peak, label]):.2g}|{alternatives}"
        )
    return records, "\n".join(lines)


def lyric_payload(lines, vocabulary):
    output = []
    inv = {v: k for k, v in vocabulary.items() if k != "<pad>"}
    for index, line in enumerate(lines):
        units = []
        for unit in line["words"]:
            try:
                labels, _ = encode_units(unit, vocabulary)
                pronunciation = " ".join(inv[i] for i in labels)
            except ValueError:
                pronunciation = None
            units.append([unit, pronunciation])
        output.append(dict(line=index, text=line["text"], units=units))
    return output

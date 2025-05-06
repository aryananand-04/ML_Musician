"""Write clip-relative markers in open formats."""

from math import isfinite

from studio.signal import MAX_CLIP_S, MAX_MS, TARGETS


FORMATS = {
    "csv": ("timing-markers.csv", "text/csv"),
    "labels": ("timing-labels.txt", "text/plain"),
    "ffmetadata": ("timing-chapters.ffmeta", "text/plain"),
}


def serialize_markers(kind, instrument, events):
    if kind not in FORMATS or instrument not in TARGETS or not isinstance(events, list) or not 1 <= len(events) <= 400:
        raise ValueError("Choose a format, instrument, and one or more detected passages.")
    rows = []
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("Each timing passage needs a start, end, offset, and evidence.")
        try:
            start, end, offset, support = (float(event[key]) for key in ("start", "end", "offset_ms", "evidence"))
        except (TypeError, KeyError, ValueError, OverflowError) as exc:
            raise ValueError("Each timing passage needs a start, end, offset, and evidence.") from exc
        trend = event.get("trend")
        if (not all(map(isfinite, (start, end, offset, support))) or not 0 <= start < end <= MAX_CLIP_S
                or abs(offset) > MAX_MS or not 0 <= support <= 1 or trend not in ("shift", "drift")):
            raise ValueError("One or more timing passages are outside the supported range.")
        first, last = round(start * 1000), round(end * 1000)
        if first >= last:
            raise ValueError("A timing passage needs at least one millisecond.")
        direction = "early" if offset < 0 else "late"
        rows.append((first, last, offset, direction, trend, support))
    rows.sort()
    if kind == "csv":
        text = ["start_s,end_s,offset_ms,instrument,direction,trend,evidence"]
        text.extend(f"{a / 1000:.3f},{b / 1000:.3f},{ms:.1f},{instrument},{direction},{trend},{score:.3f}"
                    for a, b, ms, direction, trend, score in rows)
    elif kind == "labels":
        text = [f"{a / 1000:.3f}\t{b / 1000:.3f}\t{instrument.title()} {direction} {trend} ({ms:+.1f} ms)"
                for a, b, ms, direction, trend, _ in rows]
    else:
        text = [";FFMETADATA1"]
        for a, b, ms, direction, trend, _ in rows:
            text.extend(("[CHAPTER]", "TIMEBASE=1/1000", f"START={a}", f"END={b}",
                         f"title={instrument.title()} {direction} {trend} ({ms:+.1f} ms)"))
    return "\n".join(text) + "\n"

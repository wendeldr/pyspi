"""Bad segments: stretches of a contact's signal that QC marked as not used.

The data lake writes them as ``patient_info/bad_segments`` (contact, start_sec,
end_sec; seconds from the recording start). They are NaN in the prepared
signal, sample for sample. Filters never see them: before each filter a marked
stretch is bridged with a straight line between its edge samples, and after it
the same samples are NaN again, so a stretch costs only its own samples. A
marked contact leaves the reference pool while it is marked
(``apply_reference_by_interval``), and a window leaves out every contact with a
marked sample in it; its row and column stay NaN at full matrix size.
"""

import numpy as np

from ._config import WorkflowError

# References applied after every filter, which can leave a contact out for part
# of the recording. Those resolved by MNE (channels, mapping, rest, bipolar) cannot.
FILTER_FIRST = SUPPORTED_REFERENCES = ("none", "car", "laplacian", "shaft_average", "adaptive_local")


def read_bad_segments(patient):
    """((contact, start_sec, end_sec), ...) from built metadata; () when it has none."""
    from seeg_dataset import open_patient

    info = open_patient(patient)["patient_info"]
    if "bad_segments" not in info:
        return ()
    table = info["bad_segments"]
    try:
        contacts = table["contact"][:].tolist()
        starts = [float(v) for v in table["start_sec"][:].tolist()]
        ends = [float(v) for v in table["end_sec"][:].tolist()]
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkflowError(f"invalid bad_segments table in patient metadata: {exc}") from exc
    if len({len(contacts), len(starts), len(ends)}) != 1 or any(
            not isinstance(c, str) or not c or not np.isfinite(a) or not np.isfinite(b) or not 0 <= a < b
            for c, a, b in zip(contacts, starts, ends)):
        raise WorkflowError("bad_segments needs a contact name and 0 <= start_sec < end_sec on every row")
    return tuple(zip(contacts, starts, ends))


def check_segments(segments, names, reference):
    if not segments:
        return
    unknown = sorted({c for c, _, _ in segments} - set(names))
    if unknown:
        raise WorkflowError(f"bad_segments name contacts that are not retained: {unknown}")
    if reference["method"] not in SUPPORTED_REFERENCES:
        raise WorkflowError(f"bad_segments need a reference that can leave a contact out for part of the "
                            f"recording ({', '.join(SUPPORTED_REFERENCES)}), not {reference['method']!r}")


def sample_spans(segments, names, rate, length):
    """Sample ranges [start, stop) by channel position at this rate, merged and sorted."""
    position = {name: i for i, name in enumerate(names)}
    spans = {}
    for contact, start, end in segments:
        a = min(length, max(0, round(start * float(rate))))
        b = min(length, max(0, round(end * float(rate))))
        if b > a:
            spans.setdefault(position[contact], []).append((a, b))
    merged = {}
    for row, ranges in spans.items():
        out = []
        for a, b in sorted(ranges):
            if out and a <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], b))
            else:
                out.append((a, b))
        merged[row] = out
    return merged


def bridge(values, spans):
    """Replace each span in place with a straight line between the samples around it."""
    length = values.shape[1]
    for row, ranges in spans.items():
        for a, b in ranges:
            left = values[row, a - 1] if a > 0 else None
            right = values[row, b] if b < length else None
            if left is None and right is None:
                values[row, a:b] = 0
            elif left is None or right is None:
                values[row, a:b] = right if left is None else left
            else:
                values[row, a:b] = np.linspace(left, right, b - a + 2)[1:-1]
    return values


def cut(values, spans):
    for row, ranges in spans.items():
        for a, b in ranges:
            values[row, a:b] = np.nan
    return values


def marked_spans(details, names):
    """Sample spans by channel position from preparation details (see details())."""
    marked = details.get("bad_segments", {}).get("samples_at_target_rate", {})
    position = {name: i for i, name in enumerate(names)}
    return {position[name]: [tuple(span) for span in ranges] for name, ranges in marked.items()}


def reference_array(source, names, reference, spans, path=None, block_bytes=16 * 2**20):
    """source referenced in time blocks (exact: every reference is instantaneous),
    in memory or as a file at path. Without spans the reference is fixed;
    with them each block is referenced interval by interval."""
    from ._reference import apply_shaft_reference, reference_plan

    if path is None:
        out = np.empty(source.shape, dtype=np.float64)
    else:
        out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=source.shape)
    block = max(1, block_bytes // (len(source) * 8))
    plan = None if spans else reference_plan(names, reference)
    for start in range(0, source.shape[1], block):
        stop = min(source.shape[1], start + block)
        values = source[:, start:stop]
        if spans:
            local = {row: [(max(a, start) - start, min(b, stop) - start) for a, b in ranges if a < stop and b > start]
                     for row, ranges in spans.items()}
            out[:, start:stop] = apply_reference_by_interval(values, names, reference,
                                                             {r: s for r, s in local.items() if s})
        elif reference["method"] == "car":
            out[:, start:stop] = values - values.mean(axis=0, keepdims=True)
        elif reference["method"] == "none":
            out[:, start:stop] = values
        else:
            out[:, start:stop] = apply_shaft_reference(values, names, reference, plan)
        if path is not None:
            _release_pages(out)
    if path is None:
        return out
    # Scratch is private until this function returns. Sync once after completing
    # the array, rather than fsyncing the entire mapped file after every block.
    out.flush()
    del out
    _release_pages(source)
    return np.load(path, mmap_mode="r")


def _release_pages(values):
    import mmap
    if isinstance(values, np.memmap) and hasattr(values._mmap, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
        values._mmap.madvise(mmap.MADV_DONTNEED)


def intervals(spans, length):
    """The recording cut wherever a span starts or ends: (start, stop, rows marked throughout)."""
    edges = sorted({0, length, *(e for ranges in spans.values() for a, b in ranges for e in (a, b))})
    return [(start, stop, frozenset(row for row, ranges in spans.items()
                                    if any(a <= start and stop <= b for a, b in ranges)))
            for start, stop in zip(edges, edges[1:]) if stop > start]


def outside(spans, length):
    """Samples marked on no channel; the prepared signal must be finite there."""
    keep = np.ones(length, dtype=bool)
    for ranges in spans.values():
        for a, b in ranges:
            keep[a:b] = False
    return keep


def _restricted(reference, names):
    """The reference definition for the contacts in names (the rest are marked)."""
    method = reference["method"]
    if method in ("laplacian", "shaft_average"):
        # Explicit layouts keep every contact: a marked one is a missing neighbour.
        return reference
    if method == "adaptive_local":
        from ._adaptive_reference import build_adaptive_reference
        group = {name: shaft for shaft, members in reference["shafts"].items() for name in members}
        return build_adaptive_reference(names, [group[n] for n in names], patient_id=reference["patient_id"])
    return reference


def apply_reference_by_interval(source, names, reference, spans):
    """Reference each interval against the contacts not marked in it.

    Marked contacts are NaN in their own output; a contact whose reference
    cannot be formed without the marked ones (for example a Laplacian missing
    a marked neighbour) is NaN for that interval too.
    """
    from ._reference import apply_shaft_reference, reference_plan

    method = reference["method"]
    out = np.full(source.shape, np.nan, dtype=source.dtype)
    for start, stop, marked in intervals(spans, source.shape[1]):
        rows = [i for i in range(len(names)) if i not in marked]
        if len(rows) < 1:
            continue
        values = source[rows, start:stop]
        kept = [names[i] for i in rows]
        if method == "none":
            out[rows, start:stop] = values
            continue
        if method == "car":
            if len(rows) > 1:
                out[rows, start:stop] = values - values.mean(axis=0, keepdims=True)
            continue
        definition = _restricted(reference, kept) if marked else reference
        plan = reference_plan(kept, definition)
        result = apply_shaft_reference(values, kept, definition, plan)
        available = plan[1]
        result[~available] = np.nan
        out[rows, start:stop] = result
    return out


def window_valid(data, valid, start, stop, window, names):
    """valid without the channels that have a marked (NaN) sample in this window."""
    import warnings

    finite = np.isfinite(data[valid, start:stop]).all(axis=1)
    if finite.all():
        return valid
    warnings.warn(f"Window {window}: bad segments leave out channels {[names[i] for i in valid[~finite]]}",
                  UserWarning)
    return valid[finite]


def details(segments, spans, names, rate):
    return {"segments": [[c, a, b] for c, a, b in segments],
            "samples_at_target_rate": {names[row]: [list(span) for span in ranges]
                                       for row, ranges in sorted(spans.items())},
            "marked_samples": int(sum(b - a for ranges in spans.values() for a, b in ranges)),
            "sampling_rate_hz": float(rate),
            "filtering": "linear bridge between edge samples before any filter; NaN after every filter",
            "reference": "after every filter, each interval against the contacts not marked in it",
            "windows": "a contact with any marked sample in a window is left out of that window"}

"""Continuous MNE preparation, separate from Calculator and its window caches."""

from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ._config import WorkflowError
from ._edf import read_header, select_channels
from ._reference import apply_shaft_reference, reference_plan, reference_details
from ._segments import (FILTER_FIRST, bridge, check_segments, cut, details as segment_details, marked_spans,
                        outside, reference_array, sample_spans)


FIR = dict(method="fir", phase="zero", fir_window="hamming", fir_design="firwin",
           filter_length="auto")
SLOW_HZ = .5      # resample(): content below this is interpolated, the rest goes through the polyphase filter
SLOW_PART = f"below {SLOW_HZ} Hz, linear interpolation"
ROWS = 32         # channels converted at a time, to bound the extra memory


def harmonics(rate, notch):
    if not notch["enabled"]:
        return []
    # MNE's transition_hz is split equally on the two stopband edges.
    margin = (notch["width_hz"] + notch["transition_hz"]) / 2
    line = notch["line_frequency_hz"]
    return [k * line for k in range(1, int(float(rate) / 2 / line) + 1)
            if margin < k * line < float(rate) / 2 - margin]


def resample(values, rate, target):
    """values (channels, samples) at rate, converted to target; values is used as scratch.

    The polyphase filter leaves a copy of each component, about 1/3000 of its
    size, around every multiple of the source rate. When the rate does not
    divide the target those copies of the slowest content fall inside the
    passband: from 2000 to 2048 Hz at 48 Hz, then 96 and 144 Hz. A DC-coupled
    export carries an electrode offset of tens of mV that drifts by several mV
    over minutes, which becomes 10 to 40 µV of 48 Hz ripple on a signal of
    30 µV. So the slow part (a low-pass at SLOW_HZ, which keeps the offset and
    its drift) is taken out, the rest is converted by the polyphase filter, and
    the slow part is put back by linear interpolation, whose own copies of
    content this slow are below 1e-6 of its size. Nothing is removed from the
    signal: the result is the conversion without the ripple.
    """
    import mne
    quiet = dict(n_jobs=1, verbose="ERROR")
    rate = float(rate)
    out = None
    for start in range(0, len(values), ROWS):
        fast = values[start:start + ROWS]
        slow = mne.filter.filter_data(fast, rate, None, SLOW_HZ, copy=True, **quiet, **FIR)
        fast -= slow
        fast = mne.filter.resample(fast, up=target, down=rate, method="polyphase", **quiet)
        if out is None:
            out = np.empty((len(values), fast.shape[1]))
            # The last output samples can lie up to one source sample past the last source sample.
            before, after = np.arange(values.shape[1] + 1) / rate, np.arange(fast.shape[1]) / target
        slow = np.concatenate([slow, 2 * slow[:, -1:] - slow[:, -2:-1]], axis=1)
        for row, (f, s) in enumerate(zip(fast, slow), start):
            out[row] = f + np.interp(after, before, s)
    return out


def reference_names(names, reference):
    """Validate retained-channel references and determine the resulting axes."""
    method = reference["method"]
    if method in ("laplacian", "shaft_average", "adaptive_local"):
        reference_plan(names, reference)
    required = []
    if method == "channels":
        required = reference["channels"]
    elif method == "mapping":
        required = list(reference["mapping"]) + [r for refs in reference["mapping"].values() for r in refs]
    elif method == "bipolar":
        required = reference["anode"] + reference["cathode"]
        if any(a == c for a, c in zip(reference["anode"], reference["cathode"])):
            raise WorkflowError("a bipolar pair must use different retained channels")
        if set(reference["names"]) & set(names):
            raise WorkflowError("bipolar output names must differ from retained source names")
    missing = set(required) - set(names)
    if missing:
        raise WorkflowError(f"reference channels absent from retained selection: {sorted(missing)}")
    if method != "bipolar":
        return list(names)
    retained = [n for n in names if not reference["drop_refs"] or n not in required]
    return retained + reference["names"]


@dataclass
class PreparedRecording:
    data: np.ndarray
    channel_names: list[str]
    details: dict
    elapsed_seconds: float
    bands: dict = field(default_factory=dict)
    band_directory: TemporaryDirectory | None = field(default=None, repr=False)


def prepare_recording(recording, cfg, *, channels=None, bands=None):
    """Load only retained signals, notch at each native rate, then align rates.

    Mixed-rate EDFs are opened once per native-rate group so MNE cannot silently
    FFT-resample them before our native-rate notches/polyphase conversion.
    Preparation holds continuous selected signals in RAM; result buffering is
    bounded separately. MNE converts EDF physical units to SI (normally volts).

    Every filter comes before the reference: notch, resampling, bandpass and
    the continuous band views are computed from the unreferenced signal, then
    the bandpassed signal and each band view are referenced in the same way
    (``reference_prepared``). With a reference that is fixed over time the
    order makes no difference; with bad segments the reference changes where
    a contact is marked, and filtering first keeps that change exact. The
    experiment's shared cache does the same two steps, so both give identical
    results. References applied through MNE (channels, mapping, REST,
    bipolar) are fixed and refuse bad segments; they keep their original order.
    """
    import mne
    from ._adaptive_reference import resolve_reference
    cfg = replace(cfg, reference=resolve_reference(cfg, recording))
    from ._bands import prepare_band_views, required_bands, scratch_directory
    if bands is None:
        from ._metrics import resolve_metrics
        bands = required_bands(resolve_metrics(cfg.metric_config, sampling_rate_hz=float(cfg.sampling_rate_hz)), cfg)

    started = perf_counter()
    header = read_header(recording.path)
    selection = select_channels(header, recording.channels) if channels is None else channels
    names = [name for _, name in selection]
    segments = getattr(recording, "bad_segments", ())
    check_segments(segments, names, cfg.reference)
    output_names = reference_names(names, cfg.reference)
    target = float(cfg.sampling_rate_hz)
    # Header-only open establishes MNE's public unique-name mapping, including
    # duplicate labels selected through original EDF signal indices.
    with mne.io.read_raw_edf(str(recording.path), preload=False, infer_types=False,
                             stim_channel=None, exclude_after_unique=True, verbose="ERROR") as probe:
        ordinary = [s for s in header.signals if not s.annotation]
        if len(probe.ch_names) != len(ordinary):
            raise WorkflowError("MNE channel header disagrees with EDF signal identities")
        reader_names = {s.index: name for s, name in zip(ordinary, probe.ch_names)}
    expected_samples = max(1, round(float(header.records * header.record_seconds) * target))
    prepared = np.empty((len(selection), expected_samples), dtype=np.float64)
    groups = {}
    for position, (signal, _) in enumerate(selection):
        groups.setdefault(signal.rate, []).append((position, signal))
    group_details = []
    for rate, members in groups.items():
        include = [reader_names[s.index] for _, s in members]
        with mne.io.read_raw_edf(str(recording.path), include=include, preload=False,
                                 infer_types=False, stim_channel=None, exclude_after_unique=True,
                                 verbose="ERROR") as raw:
            if not np.isclose(raw.info["sfreq"], float(rate), rtol=0, atol=1e-10):
                raise WorkflowError("MNE loaded signals at a rate different from their native EDF rate")
            values = raw.get_data(picks=include)
        if values.shape[1] != header.records * members[0][1].samples_per_record:
            raise WorkflowError("MNE sample count disagrees with EDF header")
        if not np.isfinite(values).all():
            raise WorkflowError(f"{recording.path}: retained EEG signals contain nonfinite samples")
        if segments:
            # Filters see a straight line across marked samples, never the samples themselves.
            bridge(values, sample_spans(segments, [names[p] for p, _ in members], rate, values.shape[1]))
        freqs = harmonics(rate, cfg.notch)
        if freqs:
            values = mne.filter.notch_filter(values, float(rate), freqs,
                        notch_widths=cfg.notch["width_hz"], trans_bandwidth=cfg.notch["transition_hz"],
                        n_jobs=1, copy=False, verbose="ERROR", **FIR)
        if rate != cfg.sampling_rate_hz:
            values = resample(values, rate, target)
        if values.shape[1] != expected_samples:
            raise WorkflowError("resampled native-rate groups have inconsistent sample counts")
        prepared[[p for p, _ in members]] = values
        group_details.append({"native_sampling_rate_hz": float(rate), "notch_frequencies_hz": freqs,
                              "channels": [names[p] for p, _ in members],
                              "resampled": rate != cfg.sampling_rate_hz})
        del values
    low, high = cfg.bandpass
    # Design once explicitly to record effective taps/transitions, then apply
    # the same public MNE FIR design to the entire continuous selected signal.
    taps = mne.filter.create_filter(None, target, low, high, verbose="ERROR", **FIR)
    prepared = mne.filter.filter_data(prepared, target, low, high, copy=False,
                                      n_jobs=1, verbose="ERROR", **FIR)
    if cfg.reference["method"] in FILTER_FIRST:
        spans = sample_spans(segments, names, target, prepared.shape[1])
        base = _unreferenced(cfg, bands, prepared, names, spans, segments, taps, group_details, started)
        if cfg.reference["method"] == "none":
            return base
        return reference_prepared(base, cfg, started=started)
    raw = mne.io.RawArray(prepared, mne.create_info(names, target, "eeg"), copy="auto", verbose="ERROR")
    method = cfg.reference["method"]
    plan = reference_plan(names, cfg.reference)
    if method == "car":
        raw.set_eeg_reference("average", projection=False, verbose="ERROR")
    elif method in ("channels", "mapping"):
        raw.set_eeg_reference(cfg.reference[method], projection=False, verbose="ERROR")
    elif method == "rest":
        forward = mne.read_forward_solution(cfg.reference["forward"], verbose="ERROR")
        raw.set_eeg_reference("REST", forward=forward, projection=False, verbose="ERROR")
    elif method == "bipolar":
        raw = mne.set_bipolar_reference(raw, cfg.reference["anode"], cfg.reference["cathode"],
                    ch_name=cfg.reference["names"], drop_refs=cfg.reference["drop_refs"],
                    copy=False, verbose="ERROR")
    if raw.ch_names != output_names:
        raise WorkflowError("MNE rereferencing produced an unexpected channel order")
    # get_data() gives an owned public array, independent of the temporary Raw.
    data = raw.get_data()
    raw.close()
    if method in ("laplacian", "shaft_average", "adaptive_local"):
        data = apply_shaft_reference(data, names, cfg.reference, plan)
        # Zero placeholders are never sent to metrics: the explicit mask is
        # applied even when window z-scoring is disabled.
    if not np.isfinite(data).all():
        raise WorkflowError("EEG preparation produced nonfinite samples")
    return _finish(cfg, bands, data, names, output_names, plan, taps, group_details, started)


def _details(cfg, reference, data, names, taps, group_details, extra=None):
    low, high = cfg.bandpass
    target = float(cfg.sampling_rate_hz)
    return {"sampling_rate_hz": target, "samples": data.shape[1], "units": "SI (EDF physical units)",
            "native_rate_groups": group_details, "reference": reference,
            "reference_pool": names if reference["method"] == "car" else None,
            "bandpass": {"low_hz": low, "high_hz": high, **FIR, "taps": len(taps),
                         "lower_transition_hz": min(max(low * .25, 2), low),
                         "upper_transition_hz": min(max(high * .25, 2), target / 2 - high)},
            "notch": {**cfg.notch, **FIR}, "resampling_method": "polyphase",
            "resampling_slow_part": SLOW_PART, **(extra or {})}


def _unreferenced(cfg, bands, prepared, names, spans, segments, taps, group_details, started):
    """The bandpassed signal and its band views before any reference; marked samples NaN.

    Marked samples are still bridged here, so the band filters never see them;
    they are cut to NaN in the signal and every band view afterwards.
    """
    from ._bands import prepare_band_views, scratch_directory
    extra = {"bad_segments": segment_details(segments, spans, names, cfg.sampling_rate_hz)} if spans else None
    details = _details(cfg, {"method": "none"}, prepared, names, taps, group_details, extra)
    band_directory = (TemporaryDirectory(prefix="pyspi-continuous-bands-", dir=scratch_directory(cfg))
                      if bands else None)
    views, band_details = prepare_band_views(prepared, cfg, bands, spans=spans,
        directory=None if band_directory is None else band_directory.name)
    cut(prepared, spans)  # a band equal to the bandpass is this same array
    if band_details:
        details["continuous_bands"] = band_details
    if not np.isfinite(prepared[:, outside(spans, prepared.shape[1])]).all():
        raise WorkflowError("EEG preparation produced nonfinite samples")
    return PreparedRecording(prepared, list(names), details, perf_counter() - started, views, band_directory)


def reference_prepared(base, cfg, *, directory=None, started=None):
    """base (unreferenced) referenced as cfg.reference: the signal and every band view.

    directory (a TemporaryDirectory) holds the results as files; without it the
    signal stays in memory and band views are written beside the base's.
    """
    started = perf_counter() if started is None else started
    names = base.channel_names
    spans = marked_spans(base.details, names)
    owner = directory if directory is not None else base.band_directory

    def referenced(values, name, on_disk):
        path = Path(owner.name) / name if on_disk and owner is not None else None
        return reference_array(values, names, cfg.reference, spans, path)

    data = referenced(base.data, "referenced.npy", directory is not None)
    views = {band: data if values is base.data else referenced(values, f"referenced-band-{i}.npy", True)
             for i, (band, values) in enumerate(base.bands.items())}
    plan = reference_plan(names, cfg.reference)
    available = plan[1] if plan is not None else np.ones(len(names), dtype=bool)
    if not np.isfinite(data[np.ix_(available, outside(spans, data.shape[1]))]).all():
        raise WorkflowError("EEG preparation produced nonfinite samples")
    details = deepcopy(base.details)
    details["reference"] = deepcopy(cfg.reference)
    details["reference_pool"] = list(names) if cfg.reference["method"] == "car" else None
    if plan is not None:
        details["reference_geometry"] = reference_details(names, plan)
    details["operation_order"] = "filters (notch, resampling, bandpass, band views), then the reference"
    return PreparedRecording(data, list(names), details, perf_counter() - started, views, owner)


def _finish(cfg, bands, data, names, output_names, plan, taps, group_details, started, extra=None):
    """Preparation details and continuous band views of a signal referenced through MNE."""
    from ._bands import prepare_band_views, scratch_directory
    low, high = cfg.bandpass
    target = float(cfg.sampling_rate_hz)
    details = {"sampling_rate_hz": target, "samples": data.shape[1], "units": "SI (EDF physical units)",
               "native_rate_groups": group_details, "reference": cfg.reference,
               "reference_pool": names if cfg.reference["method"] == "car" else None,
               "bandpass": {"low_hz": low, "high_hz": high, **FIR, "taps": len(taps),
                            "lower_transition_hz": min(max(low * .25, 2), low),
                            "upper_transition_hz": min(max(high * .25, 2), target / 2 - high)},
               "notch": {**cfg.notch, **FIR}, "resampling_method": "polyphase",
               "resampling_slow_part": SLOW_PART, **(extra or {})}
    if plan is not None:
        details["reference_geometry"] = reference_details(names, plan)
    band_directory = (TemporaryDirectory(prefix="pyspi-continuous-bands-", dir=scratch_directory(cfg))
                      if bands else None)
    views, band_details = prepare_band_views(data, cfg, bands,
        directory=None if band_directory is None else band_directory.name)
    if band_details:
        details["continuous_bands"] = band_details
    return PreparedRecording(data, output_names, details, perf_counter() - started, views, band_directory)

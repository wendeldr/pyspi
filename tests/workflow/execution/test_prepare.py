from fractions import Fraction

import mne
import numpy as np
import pytest

from pyspi.workflow import load_config, WorkflowError
from pyspi.workflow._prepare import FIR, harmonics, prepare_recording, resample


@pytest.mark.parametrize("target", [128, 256, 512])
def test_continuous_sequence_matches_explicit_mne_pipeline(target, signal_edf, execution_config):
    source = signal_edf()
    path = execution_config(source=source, sampling_rate_hz=target,
                            bandpass={"low_hz": 2, "high_hz": 50},
                            recordings=[{"path": str(source), "channels": [
                                {"index": 1, "name": "B"}, {"index": 0, "name": "A"}]}])
    cfg = load_config(path)
    actual = prepare_recording(cfg.recordings[0], cfg)
    with mne.io.read_raw_edf(source, include=["EEG A1", "EEG B2"], preload=True, verbose="ERROR") as raw:
        expected = raw.get_data(picks=["EEG B2", "EEG A1"])
    expected = mne.filter.notch_filter(expected, 256, [60, 120], notch_widths=1,
                         trans_bandwidth=1, copy=False, n_jobs=1, verbose="ERROR", **FIR)
    if target != 256:
        expected = mne.filter.resample(expected, up=target, down=256, method="polyphase", n_jobs=1, verbose="ERROR")
    expected = mne.filter.filter_data(expected, target, 2, 50, copy=False, n_jobs=1, verbose="ERROR", **FIR)
    expected -= expected.mean(axis=0)
    if target == 256:  # not resampled: bit for bit the explicit pipeline
        np.testing.assert_array_equal(actual.data.view(np.uint64), expected.view(np.uint64))
    else:  # the slow part is interpolated (resample); plain polyphase is the same signal plus its ripple
        inner = slice(2 * target, -2 * target)
        np.testing.assert_allclose(actual.data[:, inner], expected[:, inner], rtol=0,
                                   atol=1e-3 * np.abs(expected).max())
    np.testing.assert_allclose(actual.data.mean(axis=0), 0, atol=1e-20)
    assert actual.channel_names == ["B", "A"]
    assert actual.data.shape == (2, 20*target)
    assert actual.details["reference_pool"] == ["B", "A"]
    assert actual.details["bandpass"]["taps"] > 1


def test_mixed_rate_groups_preserve_native_notches(signal_edf, execution_config):
    source = signal_edf(rate=[128, 256], labels=("EEG low", "EEG high"))
    cfg = load_config(execution_config(source=source, reference="none", sampling_rate_hz=512,
                                      bandpass={"low_hz": 2, "high_hz": 100}))
    result = prepare_recording(cfg.recordings[0], cfg)
    assert result.data.shape == (2, 10240)
    groups = result.details["native_rate_groups"]
    assert [g["notch_frequencies_hz"] for g in groups] == [[60], [60, 120]]
    # Independent signal check after edge trimming: retain 10 Hz, suppress 60 Hz.
    for channel in result.data[:, 2048:-2048]:
        power = np.abs(np.fft.rfft(channel))
        freq = np.fft.rfftfreq(len(channel), 1/512)
        assert power[np.argmin(abs(freq-60))] < .002 * power[np.argmin(abs(freq-10))]


@pytest.mark.parametrize("target", [250, 256, 500])
def test_constant_offset_does_not_reach_the_prepared_signal(target, edf, execution_config):
    """250 to 256 Hz is the 2000 to 2048 Hz ratio (128/125): the resampler turns a
    constant offset into ripple inside the passband (6 Hz here, 48 Hz there)."""
    t = np.arange(250 * 20) / 250
    signal = np.rint(300 * np.sin(2 * np.pi * 10 * t) + 120 * np.sin(2 * np.pi * 23 * t + .4))
    prepared = {}
    for name, offset in (("centred", 0), ("offset", 30000)):
        source = edf(labels=("EEG A1", "EEG B2"), samples=(250, 250), records=20,
                     values=[signal + offset, -signal + offset], name=f"{name}.EDF")
        cfg = load_config(execution_config(source=source, reference="none", sampling_rate_hz=target,
                                          bandpass={"low_hz": 2, "high_hz": 50}))
        prepared[name] = prepare_recording(cfg.recordings[0], cfg)
    centred, offset = prepared["centred"].data, prepared["offset"].data
    assert centred.shape == (2, 20 * target)
    # With the offset going through the polyphase filter the two differed by 5% of the signal at 256 Hz.
    np.testing.assert_allclose(offset, centred, rtol=0, atol=1e-9 * np.abs(centred).max())
    assert prepared["offset"].details["resampling_slow_part"] == "below 0.5 Hz, linear interpolation"


@pytest.mark.parametrize("rate,target", [(2000, 2048), (512, 2048), (1024, 2048), (2048, 512)])
def test_resample_keeps_a_drifting_offset_out_of_the_passband(rate, target):
    """Against the signal's own formula: an offset of 30000 that drifts by 3000, under a signal of 30."""
    def slow(t):
        return np.stack([30000 + 1500 * np.sin(2 * np.pi * .02 * t + .5) + 400 * np.sin(2 * np.pi * .11 * t)] * 2)

    def fast(t):
        return np.stack([20 * np.sin(2 * np.pi * 7 * t + .2) + 10 * np.sin(2 * np.pi * 41 * t),
                         6 * np.sin(2 * np.pi * 133 * t + 1.)])
    before, after = np.arange(rate * 40) / rate, np.arange(target * 40) / target
    inner = slice(5 * target, -5 * target)   # away from the ends, where the polyphase filter is approximate
    plain = lambda values: mne.filter.resample(values, up=float(target), down=float(rate),
                                               method="polyphase", verbose="ERROR")
    actual = resample(slow(before) + fast(before), rate, float(target))
    truth = slow(after) + fast(after)
    assert actual.shape == truth.shape
    error = np.abs(actual - truth)[:, inner].max()
    assert error < .05                       # of a 30-unit signal: the polyphase filter's own accuracy
    # The fast part is converted exactly as before; only the slow part is treated differently.
    difference = actual - resample(slow(before), rate, float(target)) - plain(fast(before))
    assert np.abs(difference[:, inner]).max() < 1e-3 and np.abs(difference).max() < .1
    # The slow part on its own is exact to the last sample, which lies past the last source sample.
    assert np.abs(resample(slow(before), rate, float(target)) - slow(after)).max() < .05
    if rate < target:                        # what this replaces: ripple of 1/3000 of the offset
        assert np.abs(plain(slow(before)) - slow(after))[:, inner].max() > 10


@pytest.mark.parametrize("rate,expected", [(512, [60,120,180,240]), (1024, list(range(60, 481, 60))),
                                          (2048, list(range(60, 1021, 60))), (120, [])])
def test_harmonics_respect_native_nyquist(rate, expected):
    notch = {"enabled": True, "line_frequency_hz": 60, "width_hz": 1, "transition_hz": 1}
    assert harmonics(Fraction(rate), notch) == expected
    assert harmonics(rate, {**notch, "enabled": False}) == []


@pytest.mark.parametrize("reference", ["none", {"method": "channels", "channels": ["EEG B2"]},
                                     {"method": "mapping", "mapping": {"EEG A1": ["EEG B2"]}},
                                     {"method": "bipolar", "anode": ["EEG B2"], "cathode": ["EEG A1"], "names": ["B-A"]}])
def test_reference_choices_use_retained_channel_identity(reference, execution_config):
    cfg = load_config(execution_config(reference=reference, notch={"enabled": False}))
    actual = prepare_recording(cfg.recordings[0], cfg)
    base = load_config(execution_config(source=cfg.recordings[0].path, reference="none", notch={"enabled": False}))
    unreferenced = prepare_recording(base.recordings[0], base).data
    method = reference if isinstance(reference, str) else reference["method"]
    if method == "none":
        expected = unreferenced
    elif method == "channels":
        expected = unreferenced - unreferenced[1]
    elif method == "mapping":
        expected = unreferenced.copy()
        expected[0] -= unreferenced[1]
    else:
        assert actual.channel_names == ["B-A"]
        expected = (unreferenced[1] - unreferenced[0])[None]
    np.testing.assert_array_equal(actual.data, expected)


def test_duplicate_and_empty_edf_labels_select_by_index(signal_edf, execution_config):
    source = signal_edf(labels=("EEG A", "EEG A", ""))
    cfg = load_config(execution_config(source=source, reference="none", recordings=[
        {"path": str(source), "channels": [{"index": 1, "name": "second"}, {"index": 2, "name": "empty"}]}]))
    actual = prepare_recording(cfg.recordings[0], cfg)
    assert actual.channel_names == ["second", "empty"]
    assert np.isfinite(actual.data).all()


def test_absent_reference_fails_preflight(execution_config):
    from pyspi.workflow import preflight
    path = execution_config(reference={"method": "channels", "channels": ["ECG unused"]})
    with pytest.raises(WorkflowError, match="absent from retained"):
        preflight(path)


def test_rest_with_real_mne_forward_solution(signal_edf, execution_config, tmp_path):
    names = ["EEG A", "EEG B", "EEG C"]
    source = signal_edf(labels=tuple(names))
    info = mne.create_info(names, 256, "eeg")
    info.set_montage(mne.channels.make_dig_montage(ch_pos={
        names[0]: [0., .08, .04], names[1]: [.06, 0., .06], names[2]: [-.06, 0., .06]}, coord_frame="head"))
    src = mne.setup_volume_source_space(subject=None, pos=50., sphere=(0., 0., 0., .07), exclude=10., verbose="ERROR")
    sphere = mne.make_sphere_model(r0=(0.,0.,0.), head_radius=.09, verbose="ERROR")
    forward = mne.make_forward_solution(info, trans=None, src=src, bem=sphere,
                                       eeg=True, meg=False, mindist=5., n_jobs=1, verbose="ERROR")
    path = tmp_path / "test-fwd.fif"
    mne.write_forward_solution(path, forward, overwrite=True, verbose="ERROR")
    cfg = load_config(execution_config(source=source, reference={"method": "rest", "forward": str(path)}))
    actual = prepare_recording(cfg.recordings[0], cfg)
    base_cfg = load_config(execution_config(source=source, reference="none"))
    base = prepare_recording(base_cfg.recordings[0], base_cfg).data
    raw = mne.io.RawArray(base.copy(), info, verbose="ERROR")
    raw.set_eeg_reference("REST", forward=mne.read_forward_solution(path, verbose="ERROR"), verbose="ERROR")
    np.testing.assert_array_equal(actual.data, raw.get_data())

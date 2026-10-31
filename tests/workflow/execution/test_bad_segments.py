"""Bad segments: marked samples are NaN, never filtered into anything, out of the reference while marked."""
from dataclasses import replace

import numpy as np
import pytest

from seeg_dataset import create_patient, open_run
from pyspi.workflow import load_config, preflight, run, WorkflowError
from pyspi.workflow._prepare import prepare_recording
from pyspi.workflow._segments import apply_reference_by_interval, bridge, intervals

RATE, RECORDS = 256, 20
LABELS = ("EEG A1", "EEG A2", "EEG A3", "EEG A4")


def recording_values(artifact):
    t = np.arange(RATE * RECORDS) / RATE
    values = [np.rint(3000 * np.sin(2 * np.pi * (7 + 2 * i) * t + i) + 400 * np.sin(2 * np.pi * 23 * t))
              for i in range(len(LABELS))]
    if artifact:
        values[1][8 * RATE:10 * RATE] = 30000  # a huge step on A2 between 8 and 10 s
    return values


def source(edf, artifact=True, name="signals.EDF"):
    return edf(labels=LABELS, samples=(RATE,) * len(LABELS), records=RECORDS, values=recording_values(artifact),
               name=name)


def prepared(edf, execution_config, reference, segments=(("A2", 8., 10.),), artifact=True):
    path = source(edf, artifact, name=f"{'junk' if artifact else 'clean'}.EDF")
    cfg = load_config(execution_config(source=path, sampling_rate_hz=RATE, reference=reference,
                                       bandpass={"low_hz": 2, "high_hz": 80},
                                       recordings=[{"path": str(path), "channels": [
                                           {"index": i, "name": f"A{i + 1}"} for i in range(len(LABELS))]}]))
    return prepare_recording(replace(cfg.recordings[0], bad_segments=segments), cfg, bands=((8, 30),))


@pytest.mark.parametrize("reference", ["none", "car"])
def test_marked_samples_are_nan_and_the_junk_reaches_nothing(edf, execution_config, reference):
    junk = prepared(edf, execution_config, reference)
    clean = prepared(edf, execution_config, reference, artifact=False)
    marked = slice(8 * RATE, 10 * RATE)
    assert np.isnan(junk.data[1, marked]).all()
    assert np.isfinite(np.delete(junk.data[1], np.r_[marked])).all()
    assert np.isfinite(np.delete(junk.data, 1, axis=0)).all()
    # The step only ever sat under the bridge, so every other sample matches the clean recording.
    np.testing.assert_allclose(junk.data, clean.data, rtol=0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(junk.bands[(8, 30)], clean.bands[(8, 30)], rtol=0, atol=1e-12, equal_nan=True)
    assert np.isnan(junk.bands[(8, 30)][1, marked]).all() and np.isfinite(junk.bands[(8, 30)][0]).all()
    assert junk.details["bad_segments"]["marked_samples"] == 2 * RATE


def test_car_leaves_a_marked_contact_out_only_while_marked(edf, execution_config):
    car = prepared(edf, execution_config, "car").data
    base = prepared(edf, execution_config, "none").data
    marked, before = slice(8 * RATE, 10 * RATE), slice(0, 8 * RATE)
    others = [0, 2, 3]
    np.testing.assert_allclose(car[others, marked], base[others, marked] - base[others, marked].mean(axis=0),
                               atol=1e-12)
    np.testing.assert_allclose(car[:, before], base[:, before] - base[:, before].mean(axis=0), atol=1e-12)


def test_local_references_change_rule_while_a_neighbour_is_marked():
    rng = np.random.default_rng(3)
    names = ["A1", "A2", "A3", "A4", "A5"]
    source = rng.normal(size=(5, 40))
    spans = {1: [(10, 20)]}  # A2 marked over samples 10-20
    assert intervals(spans, 40) == [(0, 10, frozenset()), (10, 20, frozenset({1})), (20, 40, frozenset())]
    from pyspi.workflow._adaptive_reference import build_adaptive_reference
    adaptive = build_adaptive_reference(names, ["A"] * 5, patient_id="p")
    out = apply_reference_by_interval(source, names, adaptive, spans)
    np.testing.assert_allclose(out[2, :10], source[2, :10] - (source[1, :10] + source[3, :10]) / 2)
    # While A2 is out: A3 is a weighted Laplacian of A1 (two spacings) and A4 (one); A1 becomes bipolar to A3
    np.testing.assert_allclose(out[2, 10:20], source[2, 10:20] - source[0, 10:20] / 3 - 2 * source[3, 10:20] / 3)
    np.testing.assert_allclose(out[0, 10:20], source[0, 10:20] - source[2, 10:20])
    assert np.isnan(out[1, 10:20]).all() and np.isfinite(out[1, :10]).all()
    laplacian = {"method": "laplacian", "shafts": {"A": names}}
    out = apply_reference_by_interval(source, names, laplacian, spans)
    assert np.isnan(out[2, 10:20]).all()  # its neighbour A2 is missing there
    np.testing.assert_allclose(out[2, 20:], source[2, 20:] - (source[1, 20:] + source[3, 20:]) / 2)


def test_bridge_is_a_straight_line_between_the_samples_around_a_span():
    values = np.array([[0., 1, 9, 9, 4, 5], [7, 7, 7, 7, 7, 7]])
    bridge(values, {0: [(2, 4)], 1: [(0, 2)]})
    np.testing.assert_array_equal(values[0], [0, 1, 2, 3, 4, 5])
    np.testing.assert_array_equal(values[1, :2], [7, 7])  # at the start: the first sample after it


def dataset(tmp_path, segments):
    root = tmp_path / "lake"
    patient = root / "example.zarr"
    contacts = [f"A{i + 1}" for i in range(len(LABELS))]
    groups = {"edf_history": {"contact": contacts, "edf_label": list(LABELS), "used": [True] * len(LABELS)}}
    if segments is not None:
        groups["bad_segments"] = {"contact": np.array([c for c, _, _ in segments], dtype=np.dtypes.StringDType()),
                                  "start_sec": np.array([a for _, a, _ in segments], dtype=np.float64),
                                  "end_sec": np.array([b for _, _, b in segments], dtype=np.float64)}
    create_patient(patient, "example", arrays={"electrode": contacts, "electrodegroup": ["A"] * len(contacts)},
                   groups=groups)
    return root


def lake_config(execution_config, path, root, **changes):
    return execution_config(source=path, recordings=[{"path": str(path), "patient_id": "example",
                                                     "recording_id": "baseline"}],
                            dataset={"directory": str(root)}, output_directory=None, sampling_rate_hz=RATE,
                            bandpass={"low_hz": 2, "high_hz": 80}, output_batch_mib=1, **changes)


def test_a_window_with_marked_samples_leaves_that_contact_out_at_full_size(edf, execution_config, tmp_path):
    root = dataset(tmp_path, [("A2", 8.2, 9.)])  # windows 16 and 17 of 0.5 s
    cfg = load_config(lake_config(execution_config, source(edf), root))
    assert preflight(cfg).recordings[0]["bad_segments"] == [["A2", 8.2, 9.]]
    with pytest.warns(UserWarning, match="bad segments leave out channels"):
        [path] = run(cfg)
    reader = open_run(path)
    matrices = reader.load(reader.metrics[0])
    assert matrices.shape == (4, 4, 40)
    for window in (16, 17):
        assert np.isnan(matrices[1, :, window]).all() and np.isnan(matrices[:, 1, window]).all()
        others = matrices[np.ix_([0, 2, 3], [0, 2, 3], [window])][..., 0]
        assert np.isfinite(others[~np.eye(3, dtype=bool)]).all()
    assert np.isfinite(matrices[1, 0, 15]) and np.isfinite(matrices[1, 0, 18])
    import json
    assert json.loads((path / "run.json").read_text())["contract"]["bad_segments"] == [["A2", 8.2, 9.]]
    events = list(reader.diagnostics(reader.metrics[0]))
    assert "A2" in events[16]["window_preprocessing_warnings"][0]["message"]


def test_parallel_workers_and_the_shared_cache_give_the_same_marked_results(edf, execution_config, tmp_path):
    from pyspi.workflow._shared_prepare import SharedPreparation
    root = dataset(tmp_path, [("A2", 8.2, 9.)])
    path = source(edf)
    serial = load_config(lake_config(execution_config, path, root, run_name="serial"))
    [one] = run(serial)
    parallel = load_config(lake_config(execution_config, path, root, run_name="parallel",
                                       execution={"workers": 2, "threads_per_worker": 1}))
    [two] = run(parallel)
    first, second = open_run(one), open_run(two)
    np.testing.assert_array_equal(first.load(first.metrics[0]), second.load(second.metrics[0]))



@pytest.mark.parametrize("segments", [None, [("A2", 8.2, 9.), ("A3", 0., 1.5)]])
@pytest.mark.parametrize("reference", ["car", {"method": "adaptive_local"},
                                       {"method": "shaft_average", "shafts": "metadata"}])
def test_the_shared_cache_and_direct_preparation_are_identical(edf, execution_config, tmp_path, segments,
                                                               reference):
    from pyspi.workflow._shared_prepare import SharedPreparation
    root = dataset(tmp_path, segments)
    cfg = load_config(lake_config(execution_config, source(edf), root, reference=reference))
    report = preflight(cfg)
    recording = report.configuration.recordings[0]
    job = replace(report.configuration, reference=report.recordings[0]["reference"])
    bands = ((8, 30), (2, 80))  # one band equal to the bandpass
    cache = SharedPreparation(max_bytes=2**30, band_unions={})
    shared = cache(recording, job, bands=bands)
    direct = prepare_recording(recording, job, bands=bands)
    assert cache.stats["base_misses"] == 1
    np.testing.assert_array_equal(shared.data, direct.data)
    for band in bands:
        np.testing.assert_array_equal(shared.bands[band], direct.bands[band])
    marked = np.isnan(direct.data)
    assert marked.any() == bool(segments)
    if segments:
        assert marked[1, int(8.2 * RATE):int(9 * RATE)].all() and marked[2, :int(1.5 * RATE)].all()
        assert np.isnan(direct.bands[(8, 30)][1, int(8.2 * RATE):int(9 * RATE)]).all()
    cache.close()


def test_unmarked_metadata_keeps_the_contract_and_unsupported_references_stop(edf, execution_config, tmp_path):
    path = source(edf)
    plain = preflight(load_config(lake_config(execution_config, path, dataset(tmp_path / "plain", None))))
    assert "bad_segments" not in plain.recordings[0]
    root = dataset(tmp_path / "marked", [("A2", 1., 2.)])
    with pytest.raises(WorkflowError, match="bad_segments need a reference"):
        preflight(load_config(lake_config(execution_config, path, root,
                                          reference={"method": "channels", "channels": ["A1"]})))
    unknown = dataset(tmp_path / "unknown", [("B9", 1., 2.)])
    with pytest.raises(WorkflowError, match="not retained"):
        preflight(load_config(lake_config(execution_config, path, unknown)))

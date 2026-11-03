"""Archive an experiment's finished patients, then free their window batches.

A patient is finished when every group's ``run.json`` says ``complete``. Its whole
patient folder (``<pid>.zarr`` in dataset mode) becomes one ``<pid>.tar.zst`` with a
``<pid>.tar.zst.sha256`` beside it, in ``<output root>-archives/`` next to the
output root. The archive is tested before anything is removed: zstd's own check,
and the same file list as the folder. Each run's ``run.json`` is then marked
``archived`` with the archive's name and checksum, and only the runs'
``batches/`` folders are deleted; ``run.json``, ``recording.json`` and patient
metadata stay. Resume skips archived runs. A run whose batches disappeared
without that mark still fails resume, as before.

Rerunning is safe. Patients already archived are skipped, unfinished ones are
left alone, and a run interrupted between steps is finished from the step it
reached. Download with ``rsync -a --partial <archives>/ <destination>/`` and check
with ``sha256sum -c *.sha256`` in the destination. A downloaded, checked archive
may then be deleted here; later runs still report its patient as already archived.
"""

from dataclasses import replace
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

from ._config import WorkflowError
from ._output import atomic_json, read_json

ZSTD_LEVEL = 3    # measured: level 9 saved <0.1% more on finished outputs, which are already compressed
ZSTD_THREADS = 4


def _sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _files(root):
    return {str(p.relative_to(root.parent)) for p in root.rglob("*") if not p.is_dir()}


def _write_archive(root, archive):
    """Tar+zstd ``root`` to ``archive`` through a hidden partial name; return its sha256."""
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_name(f".{archive.name}.partial")
    with open(partial, "wb") as out:
        tar = subprocess.Popen(["tar", "-C", str(root.parent), "-cf", "-", root.name], stdout=subprocess.PIPE)
        zstd = subprocess.run(["zstd", f"-{ZSTD_LEVEL}", f"-T{ZSTD_THREADS}", "-q", "-c"], stdin=tar.stdout, stdout=out)
        tar.stdout.close()
        if tar.wait() or zstd.returncode:
            raise WorkflowError(f"{root.name}: tar/zstd failed while writing {partial}")
        out.flush()
        os.fsync(out.fileno())
    if subprocess.run(["zstd", "-t", "-q", str(partial)]).returncode:
        raise WorkflowError(f"{root.name}: archive failed zstd's integrity test: {partial}")
    zstd = subprocess.Popen(["zstd", "-dc", "-q", str(partial)], stdout=subprocess.PIPE)
    listing = subprocess.run(["tar", "-tf", "-"], stdin=zstd.stdout, capture_output=True, text=True)
    zstd.stdout.close()
    if zstd.wait() or listing.returncode:
        raise WorkflowError(f"{root.name}: cannot list archive {partial}")
    listed = {line for line in listing.stdout.splitlines() if line and not line.endswith("/")}
    if listed != _files(root):
        raise WorkflowError(f"{root.name}: archive file list differs from the folder; nothing removed")
    digest = _sha256(partial)
    os.replace(partial, archive)
    checksum = archive.with_name(archive.name + ".sha256")
    temp = checksum.with_name(f".{checksum.name}.partial")
    temp.write_text(f"{digest}  {archive.name}\n")
    os.replace(temp, checksum)
    return digest


def _recorded_digest(archive):
    checksum = archive.with_name(archive.name + ".sha256")
    if not (archive.is_file() and checksum.is_file()):
        return None
    return checksum.read_text().split()[0]


def _patients(experiment):
    """{patient_id: (patient folder, [run folders])} in configuration order, every group."""
    from .experiment import _output_path, _reports
    patients = {}
    for _, report in _reports(experiment):
        cfg = report.configuration
        for recording, entry in zip(cfg.recordings, report.recordings):
            job = replace(cfg, recordings=(recording,), reference=entry["reference"])
            path = _output_path(job, recording, entry)
            root = (cfg.dataset_directory / f"{recording.patient_id}.zarr" if cfg.dataset_directory is not None
                    else cfg.output_directory / recording.patient_id)
            if not path.resolve().is_relative_to(root.resolve()):
                raise WorkflowError(f"run folder is outside its patient folder: {path}")
            patients.setdefault(recording.patient_id, (root, []))[1].append(path)
    return patients


def archive_completed(config):
    """Archive every finished patient of an experiment; return one status per patient."""
    from .experiment import load_experiment
    from ._run import _run_lock
    for tool in ("tar", "zstd"):
        if shutil.which(tool) is None:
            raise WorkflowError(f"archive-completed needs {tool} on PATH")
    experiment = load_experiment(config)
    results = []
    for patient, (root, runs) in _patients(experiment).items():
        base = root.parent
        archive = base.parent / f"{base.name}-archives" / f"{patient}.tar.zst"
        states = [read_json(p / "run.json").get("state") if (p / "run.json").is_file() else None for p in runs]
        if any(s not in ("complete", "archived") for s in states):
            status = "not started" if all(s is None for s in states) else "unfinished"
            results.append({"patient_id": patient, "status": status})
            continue
        if all(s == "archived" for s in states):
            # Done earlier. The archive may since have been downloaded and deleted here,
            # so report it from the manifests instead of requiring the file.
            recorded = read_json(runs[0] / "run.json")["archive"]
            results.append({"patient_id": patient, "status": "already archived",
                            "archive": str(archive), "sha256": recorded["sha256"]})
            continue
        digest = _recorded_digest(archive)
        if "archived" in states and digest is None:
            raise WorkflowError(f"{patient}: runs are marked archived but {archive} or its .sha256 is missing")
        if digest is not None and "archived" not in states and _sha256(archive) != digest:
            digest = None  # an archive left by an interrupted earlier attempt that does not match; rebuild it
        status = "archived"
        if digest is None:
            digest = _write_archive(root, archive)
        for path in runs:
            with _run_lock(path):
                manifest = read_json(path / "run.json")
                if manifest.get("state") != "archived":
                    manifest["state"] = "archived"
                    manifest["archive"] = {"file": archive.name, "sha256": digest}
                    atomic_json(path / "run.json", manifest)
                if (path / "batches").exists():
                    shutil.rmtree(path / "batches")
        results.append({"patient_id": patient, "status": status, "archive": str(archive), "sha256": digest})
    return results

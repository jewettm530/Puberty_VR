#!/usr/bin/env python3
"""Add rule-based BAD intervals in the current Puberty_VR annotation format.

Place in scripts/eeg and run from the project root. Default mode previews.
"""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from preprocessing import VERSION, recording_identity

LABEL = "BAD_first_half_batch"


def applies(subject, phase):
    return (
        (phase == "baseline" and subject >= 38)
        or (phase in {"pre_vr", "post_vr"} and 38 <= subject <= 52)
        or (phase == "recovery" and 38 <= subject <= 58)
    )


def plan(bundle, project, audit_row):
    # Read only the metadata. Waveforms and window-QC tables are unnecessary.
    with np.load(bundle, allow_pickle=False) as npz:
        meta = json.loads(str(npz["metadata"]))
    subject = int(meta["subject_id"])
    phase = meta["phase"]
    if meta["version"] != VERSION or float(meta.get("selection_cutoff_s", 0)) != 0:
        raise ValueError("older or cropped waveform. Rebuild it from the raw recording with the updated EEG_Audit.py.")
    if (meta["preprocessing_id"] != audit_row["preprocessing_id"]
            or meta["recording"] != audit_row["recording"]
            or f"sub{subject:03d}" != audit_row["subject"]
            or phase != audit_row["phase"]):
        raise ValueError("waveform does not match the latest audit entry")
    duration = float(meta["original_duration_s"])
    start = float(meta["analysis_start_s"])
    end = float(meta["analysis_end_s"])
    if not np.isfinite([duration, start, end]).all() or duration <= 0 or end <= start:
        raise ValueError("invalid original recording duration or retained time range")
    midpoint = duration / 2
    stop = min(midpoint, end)
    if stop <= start:
        raise ValueError(f"first half unavailable in the waveform (midpoint {midpoint:.3f} s)")
    identity = meta["preprocessing_id"]
    if len(identity) != 64 or any(c not in "0123456789abcdef" for c in identity):
        raise ValueError("invalid preprocessing identity")
    stem = meta["recording_stem"]
    if Path(stem).name != stem or bundle.stem != f"{stem}_Preprocessed":
        raise ValueError("bundle filename does not match its recording metadata")
    folder = project / "outputs/eeg/manual_annotations" / f"sub{subject:03d}"
    # The separate file is read as a BAD mask by the calculator and PDF viewer.
    # It deliberately uses no channel/span review filename.
    path = folder / f"{stem}_batch_first_half_{identity[:12]}_intervals.csv"
    row = {
        "subject": f"sub{subject:03d}", "recording": meta["recording"],
        "label": LABEL, "affected_channels": "AF7|AF8",
        "recording_start_s": start, "recording_end_s": stop,
        "duration_s": stop - start,
        "reviewer_note": "User-defined first-half exclusion applied in batch. No visual review implied.",
        "preprocessing_id": identity, "pipeline_version": VERSION,
    }
    content = StringIO(newline="")
    writer = csv.DictWriter(content, fieldnames=row.keys())
    writer.writeheader()
    writer.writerow(row)
    return path, content.getvalue(), f"BAD on AF7 and AF8, {start:.3f}–{stop:.3f} original seconds"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Write the previewed batch annotation files")
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    project = args.project.resolve()
    screen = project / "outputs/eeg/screening"
    bundles_dir = project / "data/processed/eeg"
    try:
        settings = json.loads((screen / "screening_settings.json").read_text())
        if (settings["pipeline_version"] != VERSION
                or settings.get("crop_protocol") != "Full timeline for all recordings"):
            raise ValueError("install the full-timeline EEG patch and rerun EEG_Audit.py")
        with (screen / "eeg_recording_qc.csv").open(newline="") as stream:
            reader = csv.DictReader(stream)
            fields = {"subject", "phase", "recording", "preprocessing_status",
                      "preprocessing_id", "status", "error"}
            if not fields.issubset(reader.fieldnames or ()):
                raise ValueError("audit table is missing required columns")
            records = {}
            for row in reader:
                key = (row["subject"], row["phase"])
                if key in records:
                    raise ValueError(f"duplicate audit entries for {key[0]} {key[1]}")
                records[key] = row
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"Cannot read the current EEG audit. Run python3 scripts/eeg/EEG_Audit.py. {exc}")

    pending = {}
    issues = []
    previous = 0
    for (subject, phase), row in records.items():
        if not applies(int(subject.removeprefix("sub")), phase):
            continue
        label = f"{subject} {phase}"
        if row["preprocessing_status"] != "COMPLETED":
            issues.append(f"{label}: {row['status']} — {row['error'] or row['recording']}")
            continue
        bundle = bundles_dir / subject / f"{Path(row['recording']).stem}_Preprocessed.npz"
        try:
            path, content, description = plan(bundle, project, row)
            if path.exists():
                if path.read_bytes() == content.encode():
                    previous += 1
                    print(f"{label}: matching batch mark already present")
                else:
                    issues.append(f"{label}: a different batch mark already exists at {path}")
            else:
                pending[path] = content
                print(f"{label}: {description}")
        except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as exc:
            issues.append(f"{label}: {exc}")

    # Old bundles can survive a failed audit or removal/renaming of a raw source.
    # Recordings missing from the current audit are reported and never planned.
    missing = set()
    for bundle in sorted(bundles_dir.glob("sub*/*_Preprocessed.npz")):
        try:
            sid, phase = recording_identity(bundle.with_name(bundle.stem.removesuffix("_Preprocessed") + ".csv"))
        except ValueError:
            continue
        key = ("sub"+sid, phase)
        if applies(int(sid), phase) and key not in records and key not in missing:
            missing.add(key)
            issues.append(f"{key[0]} {phase}: older bundle exists, but no raw recording was listed in the latest audit")

    for issue in issues:
        print(f"Skipped: {issue}")
    print(f"Skipped {len(issues)} recording(s). Existing matching marks: {previous}.")
    if args.apply:
        for path, content in pending.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8", newline="") as stream:
                stream.write(content)
        print(f"Saved {len(pending)} batch annotation file(s).")
    else:
        print(f"Preview: {len(pending)} new batch annotation file(s). Add --apply to save them.")


if __name__ == "__main__":
    main()

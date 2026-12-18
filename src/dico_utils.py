"""Small helpers shared by the notebooks (no torch): zipping outputs, collecting finished runs."""
from __future__ import annotations

import glob
import json
import os
import shutil
import zipfile


def zip_outputs(out_root, zip_path, tag=None, exclude_dirs=("model",)):
    """Zip out_root (or out_root/tag) for download. Saved model weights (folders named 'model') are
    left out because they are hundreds of MB; copy them to Google Drive instead (see copy_to_drive)."""
    base = os.path.join(out_root, tag) if tag else out_root
    parent = os.path.dirname(os.path.abspath(out_root))
    n = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in exclude_dirs]
            for f in files:
                full = os.path.join(dirpath, f)
                z.write(full, os.path.relpath(full, parent))
                n += 1
    return n


def copy_to_drive(out_root, drive_dir):
    """Copy the whole outputs folder (including model weights) to a Google Drive folder."""
    os.makedirs(drive_dir, exist_ok=True)
    dest = os.path.join(drive_dir, os.path.basename(os.path.abspath(out_root)))
    shutil.copytree(out_root, dest, dirs_exist_ok=True)
    return dest


def collect_runs(out_root):
    """Find every finished run: outputs/<model_tag>/<experiment>/seed<N>/summary.json."""
    runs = []
    for p in sorted(glob.glob(os.path.join(out_root, "*", "*", "seed*", "summary.json"))):
        with open(p) as f:
            s = json.load(f)
        s["run_dir"] = os.path.dirname(p)
        runs.append(s)
    return runs

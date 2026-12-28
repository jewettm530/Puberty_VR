"""Execute a modality's ordered list of scripts."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys


def run_pipeline(runner, steps, options=None):
    folder = Path(runner).resolve().parent
    scripts_root = folder.parent
    project_root = scripts_root.parent
    parser = argparse.ArgumentParser(description=f"Run the {folder.name} pipeline.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them.")
    args = parser.parse_args()

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(scripts_root / "setup"), str(scripts_root), env.get("PYTHONPATH")))
    )
    env.setdefault("MPLBACKEND", "Agg")
    options = options or {}
    for name in steps:
        if not (folder / name).is_file():
            parser.error(f"Missing script: {folder / name}")

    for name in steps:
        command = [sys.executable, str(folder / name), *options.get(name, ())]
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            result = subprocess.run(command, cwd=project_root, env=env)
            if result.returncode:
                parser.exit(1, f"{name} failed with exit status {result.returncode}.\n")

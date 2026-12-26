"""Sync PGHH_Master_Lab_Log.md to Google Drive for NotebookLM live refresh.

Reads Drive file mapping from `configs/master_log_drive.json` and prints the
exact `gdrive mutate update` commands so the connected NotebookLM notebook
(`https://notebook.google.com/notebook/b011a16d-eb46-4282-a3a0-4eab50f92b7e`)
can refresh with a single click.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STATE_PATH = REPO_ROOT / "configs" / "master_log_drive.json"


def main() -> None:
    if not STATE_PATH.is_file():
        print(f"[ERROR] Missing {STATE_PATH}. Upload docs to Drive first.", file=sys.stderr)
        sys.exit(1)

    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    files: dict[str, dict[str, str]] = state.get("files", {})
    do_push = "--push" in sys.argv

    print(f"NotebookLM: {state.get('notebooklm_title', '')}")
    print(f"URL:        {state.get('notebooklm_url', '')}")
    print(f"Drive Dir:  {state.get('drive_folder_url', '')}\n")

    for rel_path, info in files.items():
        local_file = REPO_ROOT / rel_path
        fid = info["drive_file_id"]
        cmd = ["gdrive", "mutate", "update", fid, str(local_file)]
        print(f"  {rel_path} -> {info['url']}")
        if do_push:
            proc = subprocess.run(cmd, check=False, text=True)
            if proc.returncode != 0:
                sys.exit(proc.returncode)
        else:
            print(f"    gdrive mutate update {fid} {local_file}")

    if not do_push:
        print("\nRe-run with --push to update all linked Google Docs in-place.")


if __name__ == "__main__":
    main()

"""Run saved-output checks from a disposable directory without loading trained weights."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    if not __debug__:
        raise SystemExit("Enable Python assertions")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        for folder in ("configs", "docs", "scripts", "src"):
            shutil.copytree(ROOT/folder, work/folder, ignore=shutil.ignore_patterns("__pycache__"))
        for p in (ROOT/"data/processed").glob("*"):
            if p.name.endswith("_guids.txt") or p.name == "groups.csv":
                (work/"data/processed").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, work/"data/processed"/p.name)
        shutil.copytree(ROOT/"results", work, dirs_exist_ok=True)
        shutil.copyfile(ROOT.parent/"test_without_label.txt", work/"phase5_results/official/test_without_label.txt")
        env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
                   HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", MPLCONFIGDIR=str(work/"mpl"))
        tasks = [
            "test_phase3.py FusionTest.test_saved_metrics_and_references FusionTest.test_search_and_early_stop FusionTest.test_controls_and_decompositions",
            "test41.py Offline", "test42.py Offline", "test5.py Offline", "tables5.py", "explore61.py"
        ]
        for task in tasks:
            print(task, flush=True)
            subprocess.run([sys.executable, *("scripts/"+task).split()], cwd=work, env=env, check=True)


if __name__ == "__main__":
    main()

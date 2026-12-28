"""Run saved-output checks from a disposable directory without loading trained weights."""
import os,hashlib,json,argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    if not __debug__:
        raise SystemExit("Enable Python assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("--prediction", type=Path, default=ROOT.parent/"test_without_label.txt")
    prediction=parser.parse_args().prediction
    lock=json.loads((ROOT/"docs/phase5_prediction_lock.json").read_text(encoding="utf8"))
    if not prediction.is_file():
        parser.error("Provide the official file with --prediction PATH")
    assert hashlib.sha256(prediction.read_bytes()).hexdigest()==lock["files"]["phase5_results/official/test_without_label.txt"], "Official bytes differ; preserve LF, do not resave"
    spec=json.loads((ROOT/"configs/phase5.json").read_text(encoding="utf8"))["provenance"]
    if (ROOT/"heads").exists():
        for item in spec["heads"]["E10_1"].values():
            assert hashlib.sha256((ROOT/"heads"/Path(item["path"]).name).read_bytes()).hexdigest()==item["sha256"]
        for k,item in spec["encoders"].items():
            for field in ("mean","std"):
                assert hashlib.sha256((ROOT/"heads"/f"{k}_{field}.f32").read_bytes()).hexdigest()==item[field+"_sha256"]
        print("3 heads + 4 statistics hashes OK")
    else:
        print("No heads in source-only checkout; checking archived predictions.")
    print("Official SHA-256 OK, verifying 511 GUIDs",flush=True)
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        for folder in ("configs", "docs", "scripts", "src"):
            shutil.copytree(ROOT/folder, work/folder, ignore=shutil.ignore_patterns("__pycache__"))
        for p in (ROOT/"data/processed").glob("*"):
            if p.name.endswith("_guids.txt") or p.name == "groups.csv":
                (work/"data/processed").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, work/"data/processed"/p.name)
        shutil.copytree(ROOT/"results", work, dirs_exist_ok=True)
        target = work/"phase5_results/official/test_without_label.txt"
        target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(prediction,target)
        env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
                   HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", MPLCONFIGDIR=str(work/"mpl"))
        tasks = [
            "test_saved.py FusionTest.test_saved_metrics_and_references FusionTest.test_search_and_early_stop FusionTest.test_controls_and_decompositions",
            "test41.py Offline", "test42.py Offline", "test5.py Offline", "tables5.py", "explore61.py"
        ]
        for task in tasks:
            print(task, flush=True)
            subprocess.run([sys.executable, *("scripts/"+task).split()], cwd=work, env=env, check=True)
        subprocess.run([sys.executable,str(ROOT/"scripts/paired_extra.py")],cwd=work,env=env,check=True)
        subprocess.run([sys.executable,str(ROOT/"scripts/ablation_ci.py")],cwd=work,env=env,check=True)
        print("PASS: 19 offline tests, tables, prediction locks and paired statistics")


if __name__ == "__main__":
    main()

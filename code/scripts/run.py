"""Explicit development pipeline; never rerun the formal holdout evaluation."""
from pathlib import Path
import argparse,subprocess,sys,os
ROOT=Path(__file__).resolve().parents[1]
STAGES={
 "audit":["phase1","check_repeat","verify"],
 "baseline":["phase2 E0 E1 E3","analyze_phase2","plot_phase2","test_phase2"],
 "fusion":["-m src.local_features","phase3","control_phase3","analyze_phase3","plot_phase3","test_phase3"],
 "intervene":["restore41","audit41","intervene41","restore41 --uniform","summary41","extra41","plot41","examples41","test41"],
 "improve":["audit42","-m src.prefix42","train42 E12-T E12-V E10 E11","analyze42","replay42","robust42","risk42","plot42","tables42","test42"],
 "restore":["engine5","validate5"],
 "predict":["infer_test"],
 "extra":["brightness"],
 "evidence":["offline"]
}
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("steps",nargs="+",choices=STAGES)
    parser.add_argument("--plan",action="store_true")
    args=parser.parse_args()
    for stage in args.steps:
        for task in STAGES[stage]:
            name,*rest=task.split()
            if name=="-m":
                assert (ROOT/(rest[0].replace(".","/")+".py")).is_file()
            else:
                name="scripts/"+name+".py"
                assert (ROOT/name).is_file()
            print("python",name,*rest,flush=True)
            if not args.plan:
                subprocess.run([sys.executable,name,*rest],cwd=ROOT,check=True,
                               env=dict(os.environ,PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1"))

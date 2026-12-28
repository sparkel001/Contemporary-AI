"""Render measured E8/17 cases in the actual CLIP crop coordinates."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from intervene41 import occlude
from src.phase41 import CK,C,R,read,table,np,torch,LABELS
from src.features import source
import shutil


def main():
    folder=R/"E8"/"seed17"
    modes=["full_0","high_0","low_0","random_5101"]
    source_rows=[read(folder/"interventions"/(m+".csv")) for m in modes]
    base,high,low,rnd=source_rows
    val=lambda d:np.array([float(r["true_p"]) for r in d])
    correct=lambda d:np.array([r["truth"]==r["prediction"] for r in d])
    before=correct(base)
    pos=val(base)-val(high)
    neg=val(base)-val(low)
    choices=[
        ("High-response hit",before&~correct(high)&correct(low),pos-neg),
        ("Original mistake corrected",~before&correct(high),-pos),
        ("High-confidence error",~before&(np.array([max(float(r[l]) for l in LABELS) for r in base])>=.9),
         np.array([max(float(r[l]) for l in LABELS) for r in base])),
        ("Low-response counterexample",before&~correct(low)&correct(high),neg-pos)]
    att=read(folder/"attention.csv")
    px=torch.load(CK/"aligned.pt",weights_only=True,map_location="cpu")
    assert px["ids"]==[r["guid"] for r in base]
    masks={(r["guid"],r["mode"]):list(map(int,r["patches"].split())) for r in read(R/"masks.csv")
           if r["owner"]=="E8_17" or (r["owner"]=="shared" and r["repeat"]=="5101")}
    directory=R/"cases"
    directory.mkdir(exist_ok=True)
    fig,axs=plt.subplots(4,5,figsize=(13.5,12.7),layout="constrained")
    chosen=set()
    records=[]
    for j,(case,keep,score) in enumerate(choices):
        # Median eligible contrast, rather than selecting the largest observed effect.
        ranked=[i for i in np.argsort(score,kind="stable") if keep[i] and i not in chosen]
        i=ranked[len(ranked)//2]
        chosen.add(i)
        g=base[i]["guid"]
        shutil.copyfile(source("E3",g),directory/f"{g}_original.jpg")
        a=np.array([float(att[i][f"p{k}"]) for k in range(49)]).reshape(7,7)
        z=px["px"][i:i+1]
        images=[z]+[occlude(z,np.array([masks[g,k]])) for k in ("high","low","random")]
        for col,ax in enumerate(axs[j]):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if col==1:
                ax.imshow(a,cmap="inferno",vmin=0,vmax=a.max(),interpolation="nearest")
                ax.set_xlabel(f"Peak mass {100*a.max():.1f}%")
                plt.imsave(directory/f"{g}_response.png",a,cmap="inferno",vmin=0,vmax=a.max())
                continue
            k=col-int(col>1)
            rgb=(images[k][0].permute(1,2,0)*torch.tensor(px["sd"])+torch.tensor(px["mean"])).clamp(0,1).numpy()
            plt.imsave(directory/f"{g}_{modes[k]}.png",rgb)
            ax.imshow(rgb)
            d=source_rows[k][i]
            records.append(dict(case=case,condition=modes[k],eligible=len(ranked),**d))
            ax.set_xlabel(f"{d['prediction']}   |   {100*float(d['true_p']):.1f}%",
                          color="#006750" if d["prediction"]==d["truth"] else "#a63f23")
        axs[j,0].set_ylabel("GUID "+g+" / "+base[i]["truth"],fontweight="bold")
        axs[j,0].set_title(case,loc="left",fontsize=11,fontweight="bold")
        for col,title in enumerate(["","Token mean","Top 9","Bottom 9","Random 9"]):
            if col:
                axs[j,col].set_title(title,fontsize=11)
    fig.suptitle("E8   /   Seed 17      •      Predicted class and probability of the true class",fontsize=16)
    fig.savefig(R/"cases.png",dpi=130,bbox_inches="tight")
    table(directory/"predictions.csv",records)
    print([(r["case"],r["guid"],r["eligible"]) for r in records[::4]])


if __name__=="__main__":
    main()

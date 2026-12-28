import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from audit41 import R,read,write,np,S,L

plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#aabbbf","text.color":"#152d37","axes.labelcolor":"#152d37",
                     "axes.titleweight":"bold","axes.titlelocation":"left","axes.titlesize":12})
teal,red,blue,grey="#00786c","#c5542d","#345a96","#8796a0"
colors=[grey,blue,teal,red]
def save(name):
    plt.savefig(R/f"{name}.png",bbox_inches="tight",dpi=155)
    plt.close()


cal=read(R/"calibration.csv")
picks=["E1","E3","E4","E5","E6","E7","E8","E9"]
rows=[]
for k in picks:
    data=[r for r in cal if r["key"]==k]
    row=dict(key=k)
    for field in ("risk96","risk240","risk383","ece","brier","aurc","high_n","high_errors"):
        a=[float(r[field]) for r in data]
        row[field]=sum(a) if field.startswith("high") else np.mean(a)
    rows.append(row)
write("calibration_means.csv",rows)
risk=read(R/"risk.csv")
rel=read(R/"reliability.csv")
fig,axs=plt.subplots(2,2,figsize=(10,7.5),layout="constrained")
for i,keys in enumerate([["E1","E3","E4","E7"],["E5","E6","E8","E9"]]):
    ax,box=axs[i]
    box.plot([.33,1],[.33,1],":",color=grey)
    for k,color in zip(keys,colors):
        a=np.array([float(r["risk"]) for r in risk if r["key"]==k]).reshape(len(S),-1)
        ax.plot(100*np.arange(1,a.shape[1]+1)/a.shape[1],a.mean(0)*100,label=k,color=color,lw=1.5)
        z=[d for d in rel if d["key"]==k]
        x,y=[],[]
        for b in range(10):
            q=[r for r in z if int(r["bin"])==b]
            if q:
                for arr,f in [(x,"confidence"),(y,"acc")]:
                    arr.append(np.average([float(r[f]) for r in q],weights=[int(r["n"]) for r in q]))
        box.plot(x,y,"o-",color=color,label=k,ms=4)
    ax.set(xlabel="Coverage (%)",ylabel="Error rate (%)",ylim=(0,40),xlim=(0,100))
    box.set(xlabel="Mean top probability",ylabel="Observed accuracy",xlim=(.33,1),ylim=(0,1.02))
    ax.legend(ncol=2,frameon=False)
    box.legend(ncol=2,frameon=False)
axs[0,0].set_title("Risk at equal coverage  /  seed means")
axs[0,1].set_title("Reliability  /  pooled confidence bins")
save("calibration")

fig,axs=plt.subplots(1,2,figsize=(10.3,3.8),layout="constrained")
bias=read(R/"bias.csv")
aucs=read(R/"aucs.csv")
for i,label in enumerate(L):
    axs[0].bar(np.arange(3)+(i-1)*.25,[float(r["mean"]) for r in bias if r["label"]==label],
               label=label,color=[teal,red,blue][i],width=.23)
for j,ref in enumerate(["external","auxiliary"]):
    z=[float(r["auc"]) for r in aucs if r["reference"]==ref]
    axs[1].plot(range(3),z,"o-",label=ref,color=[blue,red][j])
for ax in axs:
    ax.set_xticks(range(3),S)
    ax.axhline(.5,color=grey,ls=":")
    ax.set_xlabel("Training seed")
    ax.legend(frameon=False,ncol=3,fontsize=9)
axs[0].set_title("E9 mean image weight by true class")
axs[0].set_ylim(0,.9)
axs[1].set_title("Can gate weight identify the correct branch?")
axs[1].set_ylabel("ROC-AUC  /  exactly one correct")
axs[1].set_ylim(.43,.61)
save("gate")

summary=read(R/"summary.csv")
paired=read(R/"paired.csv")
fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
for ax,f,title in zip(axes,["true_p","acc","macro_f1"],["True-class probability","Accuracy","Macro-F1"]):
    for i,k in enumerate(["E8","E9"]):
        subset=[next(r for r in paired if r["key"]==k and r["a"]==a and r["b"]=="full" and r["metric"]==f)
                for a in ["high","low","random"]]
        d,lo,hi=[-100*np.array([float(r[field]) for r in subset]) for field in ("delta","hi","lo")]
        ax.errorbar(d,np.arange(3)+(.10 if i else -.10),xerr=[d-lo,hi-d],fmt="o",capsize=3,color=[teal,red][i],label=k)
    ax.axvline(0,ls=":",color=grey)
    ax.set(yticks=range(3),yticklabels=["High","Low","Random"],ylim=(2.5,-.5),xlabel="Drop from original (pp)")
    ax.set_title(title)
axes[0].legend(frameon=False,loc="lower right")
fig.suptitle("9 of 49 patches masked   /   paired group bootstrap, 95% intervals")
save("occlusion")

fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
for ax,f in zip(axes,["acc","macro_f1"]):
    for j,k in enumerate(["E8","E9"]):
        v=[next(r for r in summary if r["key"]==k and r["mode"]==a) for a in ("full","text","image","perm")]
        bars=ax.bar(np.arange(4)+(j-.5)*.39,[float(r[f])*100 for r in v],.37,label=k,color=[teal,red][j])
        ax.bar_label(bars,fmt="%.1f",fontsize=9,padding=3)
    ax.set(xticks=range(4),xticklabels=["Paired","Text only","Image only","Shuffled"],ylim=(0,93))
    ax.set_title("Accuracy (%)" if f=="acc" else "Macro-F1 (%)")
    ax.legend(frameon=False,ncol=2,loc="upper right")
save("ablation")

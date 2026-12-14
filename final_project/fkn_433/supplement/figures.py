"""Render the two additional vector figures from the aggregate statistics."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import sys,json
src,diag,out=[Path(x) for x in sys.argv[1:4]]
w=list(json.loads((src/'overlap.json').read_text('utf8')).values())
d=list(json.loads(diag.read_text('utf8'))['windows'].values())
out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':8.7,'pdf.fonttype':42,'axes.linewidth':.65,'axes.axisbelow':True})
blue='#133f60';copper='#b0521b';ink='#172c3c';light='#c2d4d8'
def save(fig,file,title):
    fig.savefig(out/file,metadata={'Title':title,'ModDate':None,'CreationDate':None})
    plt.close(fig)
fig,ax=plt.subplots(figsize=(3.47,2.1))
fig.subplots_adjust(left=.145,right=.975,bottom=.233,top=.835)
ax.spines[['left','right','top']].set_visible(False)
ax.tick_params(axis='y',length=0,pad=3)
ax.tick_params(axis='x',length=0,pad=3)
ax.grid(axis='y',lw=.45,color='#dadada')
ax.set_yticks([0,20,40],['0%','20%','40%'])
ax.set_ylim((0,58))
for i,(row,legend,c) in enumerate(zip(w,['June','August'],[blue,copper])):
    x=np.arange(3)+.19*(2*i-1)
    arr=row['shared_count']
    data=100*np.array([sum(arr[:9]),arr[9],arr[10]])/row['buyers']
    rects=ax.bar(x,data,width=.345,color=c,edgecolor=c,label=legend,linewidth=.7)
    for pos,val in zip(x,data):
        ax.text(pos,val+1.6,f'{val:.1f}',ha='center',va='bottom',fontsize=8.4)
ax.set_xticks([0,1,2],['8 or fewer','9','10'])
ax.set_xlabel('Assets shared by the two top-ten lists',labelpad=3.2)
fig.legend(loc='upper center',ncol=2,frameon=False,borderaxespad=.12,handlelength=1,handletextpad=.45)
save(fig,'overlap.pdf','List overlap among buyers by evaluation window')
fig,ax=plt.subplots(figsize=(3.48,2.06))
fig.subplots_adjust(left=.284,right=.934,top=.78,bottom=.15)
ax.spines[:].set_visible(False)
ax.set_xlim(0,100)
ax.set_ylim(-.45,3.55)
ax.set_xticks([0,50,100],['0%','50%','100%'])
ax.tick_params(length=0,pad=2)
ax.set_yticks([3,2.12,.87,0],['June, repeat','Aug., repeat','June, first','Aug., first'])
for y,kind,date in [(3,'repeat',0),(2.12,'repeat',1),(.87,'first',0),(0,'first',1)]:
    total,retrieved,hit=d[date]['counts_target_retrieved_hit'][kind]
    perc=100*np.array([hit,retrieved-hit,total-retrieved])/total
    left=0
    for part,(width,color,label) in enumerate(zip(perc,[blue,light,copper],['Top ten','Below ten','Absent'])):
        if width>0:
            ax.barh([y],[width],height=.66,color=color,left=left,label=label if y==.87 else None)
            ax.text(left+width/2,y,f'{width:.0f}',va='center',ha='center',color=ink if part==1 else 'white',fontsize=8.1)
            left+=width
fig.legend(loc='upper center',ncol=3,frameon=False,handlelength=1,columnspacing=1.3,handletextpad=.45,borderaxespad=.12)
save(fig,'losses.pdf','Disposition of eligible purchase targets in the full ranking')

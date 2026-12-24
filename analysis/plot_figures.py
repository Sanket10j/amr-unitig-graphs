"""Rebuild the three illustrations using aggregate records only. Run with Python 3.11+, matplotlib 3.10 and NumPy 2.1."""
from pathlib import Path
import json, numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator
root=Path(__file__).resolve().parent
out=root.parent/'Figures'
out.mkdir(exist_ok=True)
a=json.loads((root/'aggregate_results.json').read_text(encoding='utf-8'))
runs=a['runs']
ink='#182b41'; blue='#235b89'; stone='#536477'; pale='#d9e3ed'; light='#ecf2f7'; rust='#87432b'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'unitig-audit-v1','text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':stone,'xtick.color':ink,'ytick.color':ink})
def save(fig,name):
    for ext in ['pdf','svg','png']:
        fig.savefig(out/(name+'.'+ext),dpi=500,facecolor='white',metadata={'Creator':'AMR study team'} if ext!='png' else {})
    plt.close(fig)
def canvas(h):
    f=plt.figure(figsize=(3.37,h/72))
    ax=f.add_axes([0,0,1,1]);ax.set(xlim=(0,243),ylim=(h,0));ax.axis('off')
    def txt(x,y,t,sz=8,w='normal',color=ink,al='left'):
        ax.text(x,y,t,fontsize=sz,ha=al,va='center',weight=w,color=color)
    def line(x,y,u,v,color=stone,lw=.8,**kw):ax.plot([x,u],[y,v],lw=lw,color=color,**kw)
    def arrow(x,y,u,v,col=stone,lw=.8):
        ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',color=col,mutation_scale=6,lw=lw,shrinkA=0,shrinkB=0))
    return f,ax,txt,line,arrow
def schematic():
    f,ax,t,line,arr=canvas(167)
    for y in [51,105]:line(0,y,243,y,pale,.8)
    def graph(x,y,bits,r=3.35):
        p=[(x-16,y+1),(x-8,y-8),(x,y+2),(x+11,y-6),(x+15,y+7)]
        for i,j in [(0,1),(1,2),(2,3),(2,4)]:line(*p[i],*p[j],stone,.9)
        for (u,v),b in zip(p,bits):ax.add_patch(Circle((u,v),r,ec=blue,fc=blue if b else 'white',lw=.9,zorder=4))
    for i,(y,name) in enumerate([(8,'XGBoost'),(62,'Genome GCN'),(116,'Unitig GraphSAGE')]):
        t(2,y,'ABC'[i],9,'bold',blue);t(84,y,name,9,'bold')
    for j,bits in enumerate(['10101','00110','11010']):
        for i,b in enumerate(bits):
            x=14+8.8*i;y=14+9.2*j
            ax.add_patch(Rectangle((x,y),7.9,8.2,ec='none',fc=blue if b=='1' else light))
            t(x+4,y+4.3,b,6.8,'normal','white' if b=='1' else ink,'center')
    arr(63,27,77,27)
    t(84,23,'One row per genome. Trees split',8.0)
    t(84,35,'on selected unitig indicators.',8)
    graph(36,80,[1,1,1,1,1],4.1);arr(63,80,77,80)
    t(84,77,'Neighbours are similar genomes.',8)
    t(84,89,'Each node receives a prediction.',8)
    graph(19,138,[1,0,1,1,0],2.94);graph(58,138,[0,1,0,1,1],2.94)
    t(19,158,'A',7.3,'bold',stone,'center');t(58,158,'B',7.3,'bold',stone,'center')
    t(84,131,'Neighbours are adjacent unitigs.',8)
    t(84,143,'The graph stays fixed. Presence',8)
    t(84,155,'varies by genome before pooling.',8)
    save(f,'representation')
def paired():
    f,ax,t,line,arr=canvas(148)
    p=a['paired'];labels=['Both correct','Jaccard only','Mash only','Both wrong']
    vals=[p[k] for k in ('both_correct','left_only','right_only','both_wrong')]
    assert sum(vals)==40 and vals[0]+vals[1]==runs['ec_j']['metrics']['correct'] and vals[0]+vals[2]==runs['ec_m']['metrics']['correct']
    t(1,7,'A   Paired outcomes',8.6,'bold');t(239,7,'40 test genomes',7.8,'normal',stone,'right')
    for j,(lab,n) in enumerate(zip(labels,vals)):
        y=24+15*j;t(1,y,lab,7.8)
        for k in range(n):
            ax.add_patch(Rectangle((68+k*5.05,y-3.9),4.1,7.8,facecolor=[blue,ink,'white','#a0abba'][j],edgecolor=stone if j==2 else 'none',lw=.75))
        t(239,y,str(n),8.2,'bold',ink,'right')
    line(1,80,242,80,pale,.85)
    t(1,91,'B   AUROC and conditional 95% intervals',8.45,'bold')
    def x(s):return 68+((s-.75)/.25)*124
    for j,(key,lab) in enumerate([('ec_j','Jaccard'),('ec_m','Mash')]):
        r=runs[key];m=r['metrics']['auroc'];lo,hi=r['intervals']['auroc'];y=107+j*15
        t(1,y,lab,8.0)
        line(x(lo),y,x(hi),y,stone,1.05)
        for v in [lo,hi]:line(x(v),y-3,x(v),y+3,stone,1)
        ax.plot(x(m),y,marker=['o','s'][j],markerfacecolor=blue if not j else 'white',markeredgecolor=blue,ms=5.3)
        t(239,y,f'{m:.4f}',8.1,'bold',ink,'right')
    line(x(.75),132,x(1),132,stone,.55)
    for s in [.75,.80,.85,.90,.95,1]:
        line(x(s),132,x(s),134,stone,.65);t(x(s),141,f'{s:.2f}',7,'normal',stone,'center')
    save(f,'paired_gcn')
def stability():
    f,ax,t,line,arr=canvas(165)
    for ii,(y,name) in enumerate([(8,'Unanimous calls on test genomes'),(88,'Features shared by all three top-100 lists')]):
        t(1,y,'AB'[ii]+'   '+name,8.45,'bold',ink)
        for j,k in enumerate(['ec_s','sa_s']):
            n=runs[k]['metrics']['n'] if ii==0 else 100
            v=runs[k]['seed_unanimous_decisions'] if ii==0 else a['overlap'][k]['intersection_top100']
            yy=y+18+18*j
            ax.text(1,yy,('E. coli','Salmonella')[j],fontstyle='italic',va='center',fontsize=7.9)
            ax.add_patch(Rectangle((54,yy-4.8),133,9.6,fc=light,ec='none'))
            if v:ax.add_patch(Rectangle((54,yy-4.8),133*v/n,9.6,fc=blue if j==0 else stone,ec='none'))
            else:line(54,yy-4.8,54,yy+4.8,ink,1.3)
            t(241,yy,f'{v}/{n}',8.1,'bold',ink,'right')
        for u in [0,.5,1]:
            t(54+133*u,y+52,('%d%%'%(u*100)),7.1,'normal',stone,'center')
    line(0,73,243,73,pale,.85)
    t(1,156,'Attributions use validation records only.',7.8,'normal',stone)
    save(f,'stability')
if __name__=='__main__':schematic();paired();stability()

"""Render revision figures from stored estimates, without modifying data."""
from pathlib import Path
import json,textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Patch
from matplotlib.lines import Line2D
import networkx as nx

ROOT=Path(__file__).resolve().parents[2]
AN=ROOT/'data/full_sample_network'
OUT=ROOT/'figure_exports'/'all_revision_figures';OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
LABELS={'gender':'GEN','family_social_position':'FSP','class_rank':'CR','physical_activity':'PA','sleep_hours':'SLP','electronic_hours':'ST','BMI':'BMI','father_relationship':'FR','mother_relationship':'MR','peer_relationship':'PR','depression':'DEP','anxiety':'ANX','social_anxiety':'SA','loneliness':'LON','NSSI':'NSSI','flourishing':'FLO','resilience':'RES','peer_victimization':'PV','helicopter_parenting':'HPPQ','MSPSS_Family':'FAM','MSPSS_Friends':'FRI','MSPSS_SignificantOther':'SO','learning_atmosphere':'TASS','school_academic_satisfaction':'AS','fear_of_failure':'FF'}
def save(fig,name):
    for ext in ['pdf','svg']:fig.savefig(OUT/(name+'.'+ext),bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/(name+'.png'),dpi=400,bbox_inches='tight',facecolor='white')
    plt.close(fig)

# Contract: the workflow separates outcome discrimination from connectivity and
# identifies revision-stage checks. No prospective/causal arrows are drawn.
fig,ax=plt.subplots(figsize=(7.2,5.3));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
def box(x,y,w,h,text,color='#eef2f5'):
    p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.012',facecolor=color,edgecolor='#738393',linewidth=.8);ax.add_patch(p)
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=8,linespacing=1.4)
def arrow(x,y,xx,yy):ax.annotate('',xy=(xx,yy),xytext=(x,y),arrowprops={'arrowstyle':'->','lw':.9,'color':'#596775'})
box(.16,.84,.68,.12,'Cross-sectional school survey: 2,742 students; two schools\n18-item SCREEN; 25 concurrent candidate correlates')
box(.03,.51,.44,.23,'Classification and continuous-score models\nOriginal random holdout: 1,919 / 823\nSix classifiers; AUC-based training selection\nRevision: school-held-out and input-omission checks','#e8f0f7')
box(.53,.51,.44,.23,'Predictor networks\nSCREEN-positive n = 872; negative n = 1,843\nSpearman EBICglasso; accuracy and stability\nRevision: full-sample n = 2,715','#edf3eb')
arrow(.36,.84,.25,.75);arrow(.64,.84,.75,.75)
box(.03,.29,.44,.12,'Permutation importance\nModel reliance conditional on other inputs','#e8f0f7')
box(.53,.29,.44,.12,'Strength and expected influence\nConditional connectivity among correlates','#edf3eb')
arrow(.25,.51,.25,.42);arrow(.75,.51,.75,.42)
box(.16,.06,.68,.13,'Separate component reporting + exploratory weighted summary\nNormalization, network-source and fixed-weight sensitivity\nConcurrent association; no causal or operational screening claim')
arrow(.25,.29,.36,.20);arrow(.75,.29,.64,.20)
save(fig,'Figure1_workflow')

# Contract: the same coordinates and edge-width mapping allow descriptive
# comparison, while node colours encode measurement domains, not importance.
pos=pd.read_csv(ROOT/'data/binary_cutoff41/network_edges_group1.csv',index_col=0)
neg=pd.read_csv(ROOT/'data/binary_cutoff41/network_edges_group0.csv',index_col=0)
assert list(pos)==list(neg) and np.allclose(pos,pos.T) and np.allclose(neg,neg.T)
nodes=list(pos);avg=(pos.abs()+neg.abs())/2
g=nx.from_pandas_adjacency(avg);layout=nx.spring_layout(g,seed=20260911,k=.60,iterations=500,weight='weight')
# Separate nearby nodes deterministically while preserving one shared layout.
coords=np.array([layout[v] for v in nodes])
for _ in range(250):
    for i in range(len(nodes)):
        for j in range(i):
            delta=coords[i]-coords[j];dist=np.linalg.norm(delta)
            if dist<.19:
                shift=delta/max(dist,1e-8)*(.19-dist)*.51
                coords[i]+=shift;coords[j]-=shift
layout=dict(zip(nodes,coords))
pd.DataFrame(layout,index=['x','y']).T.rename_axis('feature').to_csv(OUT/'network_layout.csv')
domains={}
for name,values in {
 'Lifestyle / demographic':['gender','physical_activity','sleep_hours','electronic_hours','BMI'],
 'Psychological':['depression','anxiety','social_anxiety','loneliness','NSSI','flourishing','resilience','fear_of_failure'],
 'Family / relational':['family_social_position','father_relationship','mother_relationship','helicopter_parenting','MSPSS_Family','MSPSS_SignificantOther'],
 'School experience':['class_rank','peer_relationship','peer_victimization','MSPSS_Friends','learning_atmosphere','school_academic_satisfaction']}.items():
    domains.update({v:name for v in values})
palette={'Lifestyle / demographic':'#e9e3d3','Psychological':'#cddfed','Family / relational':'#dddfcf','School experience':'#e8d4d2'}
fig,axes=plt.subplots(1,2,figsize=(7.2,4.5))
for ax,a,title in zip(axes,[pos,neg],['a  SCREEN-positive (n = 872)','b  SCREEN-negative (n = 1,843)']):
    graph=nx.from_pandas_adjacency(a)
    edges=list(graph.edges(data=True))
    nx.draw_networkx_edges(graph,layout,ax=ax,edgelist=[(u,v) for u,v,d in edges],width=[abs(d['weight'])*5.8 for u,v,d in edges],edge_color=['#387fa3' if d['weight']>0 else '#b26750' for u,v,d in edges],alpha=.65)
    nx.draw_networkx_nodes(graph,layout,ax=ax,node_size=205,node_color=[palette[domains[v]] for v in nodes],edgecolors='#66727a',linewidths=.5)
    nx.draw_networkx_labels(graph,layout,ax=ax,labels=LABELS,font_size=6.4,font_family='Arial')
    ax.set_title(title,loc='left',fontsize=9,fontweight='bold');ax.axis('off');ax.set_xlim(coords[:,0].min()-.15,coords[:,0].max()+.15);ax.set_ylim(coords[:,1].min()-.15,coords[:,1].max()+.15)
handles=[Patch(facecolor=c,edgecolor='#66727a',label=k) for k,c in palette.items()]
handles += [Line2D([0],[0],color='#387fa3',label='Positive edge'),Line2D([0],[0],color='#b26750',label='Negative edge')]
fig.legend(handles=handles,loc='lower center',ncol=3,fontsize=7,bbox_to_anchor=(.5,-.02))
fig.subplots_adjust(bottom=.17,wspace=.08)
save(fig,'Figure3_predictor_networks')

# Contract: side-by-side dot plots preserve the distinct scales and meanings of
# importance and strength. No uncertainty interval is invented for centrality.
d=pd.read_csv(AN/'importance_network_comparison.csv').sort_values('importance',ascending=False)
fig,axes=plt.subplots(1,2,figsize=(7.2,6),sharey=True)
y=np.arange(len(d))
axes[0].errorbar(d.importance,y,xerr=d.fold_sd,fmt='o',ms=3,color='#3f789b',ecolor='#a6bdcc',elinewidth=.8)
axes[0].axvline(0,color='#999',lw=.6);axes[0].set_xlabel('Decrease in AUC (mean ± fold SD)')
axes[0].set_title('a  SVM permutation importance',loc='left',fontsize=9,fontweight='bold')
for column,label,col,mark in [('strength_positive','Positive group','#567b52','o'),('strength_full','Full sample','#aa735b','s')]:
    axes[1].scatter(d[column],y,label=label,s=15,color=col,marker=mark)
axes[1].set_xlabel('Raw network strength');axes[1].set_title('b  Conditional connectivity',loc='left',fontsize=9,fontweight='bold');axes[1].legend(loc='lower right',fontsize=7)
axes[0].set_yticks(y,[LABELS[v] for v in d.feature]);axes[0].invert_yaxis()
for ax in axes:ax.grid(axis='y',color='#eee',lw=.5);ax.set_axisbelow(True)
fig.tight_layout();save(fig,'FigureS5_separate_components')
contract={'backend':'Python','archetypes':['schematic-led composite','quantitative grid'],'data':'Stored model and network estimates; no data correction','network':'Shared deterministic layout; all nonzero edges retained; same width mapping; domains do not encode outcome effects','permutation_uncertainty':'Five-fold SD, not confidence interval','exports':'Editable PDF/SVG and 400-dpi PNG; embedded at appropriate print width'}
(OUT/'figure_contract.json').write_text(json.dumps(contract,indent=2))
print('Revision figures exported:',OUT.resolve())

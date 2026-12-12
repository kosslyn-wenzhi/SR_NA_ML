"""Redraw manuscript Figure 3 from saved estimates and shared node coordinates."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import networkx as nx

# Change these settings to tune the figure.
FIGSIZE = (7.2, 4.5)
NODE_SIZE = 205
NODE_LABEL_SIZE = 6.4
EDGE_SCALE = 5.8
EDGE_ALPHA = .65
PANEL_TITLE_SIZE = 9
LEGEND_SIZE = 7

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=ROOT / 'figure_exports')
parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/binary_cutoff41')
args = parser.parse_args()
OUT = args.output
OUT.mkdir(parents=True, exist_ok=True)
BIN = args.data_dir
pos = pd.read_csv(BIN / 'network_edges_group1.csv', index_col=0)
neg = pd.read_csv(BIN / 'network_edges_group0.csv', index_col=0)
nodes = list(pos)
assert nodes == list(pos.index) == list(neg.index) == list(neg)
assert np.allclose(pos, pos.T) and np.allclose(neg, neg.T)
layout_file = BIN.parent / 'network_figures' / 'network_layout.csv'
if not layout_file.exists():
    layout_file = BIN / 'network_layout.csv'
coords = pd.read_csv(layout_file, index_col=0).loc[nodes, ['x', 'y']].to_numpy()
layout = dict(zip(nodes, coords))
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
LABELS={'gender':'GEN','family_social_position':'FSP','class_rank':'CR','physical_activity':'PA','sleep_hours':'SLP','electronic_hours':'ST','BMI':'BMI','father_relationship':'FR','mother_relationship':'MR','peer_relationship':'PR','depression':'DEP','anxiety':'ANX','social_anxiety':'SA','loneliness':'LON','NSSI':'NSSI','flourishing':'FLO','resilience':'RES','peer_victimization':'PV','helicopter_parenting':'HPPQ','MSPSS_Family':'FAM','MSPSS_Friends':'FRI','MSPSS_SignificantOther':'SO','learning_atmosphere':'TASS','school_academic_satisfaction':'AS','fear_of_failure':'FF'}
def save(fig,name):
    for ext in ['pdf','svg']:fig.savefig(OUT/(name+'.'+ext),bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/(name+'.png'),dpi=400,bbox_inches='tight',facecolor='white')
    plt.close(fig)

domains={}
for name,values in {
 'Lifestyle / demographic':['gender','physical_activity','sleep_hours','electronic_hours','BMI'],
 'Psychological':['depression','anxiety','social_anxiety','loneliness','NSSI','flourishing','resilience','fear_of_failure'],
 'Family / relational':['family_social_position','father_relationship','mother_relationship','helicopter_parenting','MSPSS_Family','MSPSS_SignificantOther'],
 'School experience':['class_rank','peer_relationship','peer_victimization','MSPSS_Friends','learning_atmosphere','school_academic_satisfaction']}.items():
    domains.update({v:name for v in values})
palette={'Lifestyle / demographic':'#e9e3d3','Psychological':'#cddfed','Family / relational':'#dddfcf','School experience':'#e8d4d2'}
fig,axes=plt.subplots(1,2,figsize=FIGSIZE)
for ax,a,title in zip(axes,[pos,neg],['a  SCREEN-positive (n = 872)','b  SCREEN-negative (n = 1,843)']):
    graph=nx.from_pandas_adjacency(a)
    edges=list(graph.edges(data=True))
    nx.draw_networkx_edges(graph,layout,ax=ax,edgelist=[(u,v) for u,v,d in edges],width=[abs(d['weight'])*EDGE_SCALE for u,v,d in edges],edge_color=['#387fa3' if d['weight']>0 else '#b26750' for u,v,d in edges],alpha=EDGE_ALPHA)
    nx.draw_networkx_nodes(graph,layout,ax=ax,node_size=NODE_SIZE,node_color=[palette[domains[v]] for v in nodes],edgecolors='#66727a',linewidths=.5)
    nx.draw_networkx_labels(graph,layout,ax=ax,labels=LABELS,font_size=NODE_LABEL_SIZE,font_family='Arial')
    ax.set_title(title,loc='left',fontsize=PANEL_TITLE_SIZE,fontweight='bold');ax.axis('off');ax.set_xlim(coords[:,0].min()-.15,coords[:,0].max()+.15);ax.set_ylim(coords[:,1].min()-.15,coords[:,1].max()+.15)
handles=[Patch(facecolor=c,edgecolor='#66727a',label=k) for k,c in palette.items()]
handles += [Line2D([0],[0],color='#387fa3',label='Positive edge'),Line2D([0],[0],color='#b26750',label='Negative edge')]
fig.legend(handles=handles,loc='lower center',ncol=3,fontsize=LEGEND_SIZE,bbox_to_anchor=(.5,-.02))
fig.subplots_adjust(bottom=.17,wspace=.08)
save(fig,'Figure3_predictor_networks')


from __future__ import annotations

import json, math, platform, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd, pyreadstat
import scipy.stats as st
import statsmodels.api as sm
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold

import matplotlib as mpl
import matplotlib.pyplot as plt

import os
ROOT = Path(__file__).resolve().parents[2]
BASE=ROOT/'data/binary_cutoff41'
OUT=ROOT/'reruns/additional_checks'
OUT.mkdir(parents=True, exist_ok=True)
source_sav = os.environ.get('SCREEN41_SOURCE_SAV')
if not source_sav:
    raise SystemExit('Set SCREEN41_SOURCE_SAV to the source SAV file before running this optional audit.')
SAV=Path(source_sav)
SEED=20260911

mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':0.8,'legend.frameon':False,'pdf.fonttype':42})

raw,meta=pyreadstat.read_sav(SAV,apply_value_formats=False)
ana=pd.read_csv(BASE/'analysis_data.csv')
features=[c for c in ana.columns if c!='SCREEN_cutoff41']
X=ana[features].replace([np.inf,-np.inf],np.nan)
y=ana.SCREEN_cutoff41.astype(int)
split=np.load(BASE/'split_indices.npz'); tr=split['training']; te=split['test']
model=joblib.load(BASE/'best_model.joblib')
preds=pd.read_csv(BASE/'test_predictions.csv')
svm_pred=preds[preds.model.eq('Support vector machine')].set_index('row_index').loc[te]
assert np.array_equal(svm_pred.index.to_numpy(),te)
p_test=svm_pred.probability.to_numpy(); y_test=y.iloc[te].to_numpy()

def save(df,name): df.to_csv(OUT/name,index=False)

# 1 demographics; grade follows the documented source-file batch boundary.
survey=pd.Timestamp('2025-09-28')
dob=pd.to_datetime(raw.Q5,errors='coerce')
age=((survey-dob).dt.days/365.2425)
age_years=np.floor(age)
valid_age=age.between(12,20)
grade=np.where(np.arange(len(raw))<1398,1,2)
screen=(raw[[f'J{i}' for i in range(1,19)]].sum(axis=1)>=41).astype(int)
demo=[]
for g,label in [(None,'All'),(0,'SCREEN-negative'),(1,'SCREEN-positive')]:
 idx=np.ones(len(raw),bool) if g is None else screen.eq(g).to_numpy()
 av=age[idx & valid_age.to_numpy()]
 demo.append({'group':label,'n':int(idx.sum()),'male_n':int(((raw.Q4==1)&idx).sum()),'male_pct':100*((raw.Q4==1)&idx).sum()/idx.sum(),'female_n':int(((raw.Q4==2)&idx).sum()),'female_pct':100*((raw.Q4==2)&idx).sum()/idx.sum(),'age_valid_n':int(av.notna().sum()),'age_M':av.mean(),'age_SD':av.std(ddof=1),'age_min':av.min(),'age_max':av.max(),'grade1_n':int(((grade==1)&idx).sum()),'grade1_pct':100*((grade==1)&idx).sum()/idx.sum(),'grade2_n':int(((grade==2)&idx).sum()),'grade2_pct':100*((grade==2)&idx).sum()/idx.sum()})
save(pd.DataFrame(demo),'01_demographics.csv')
save(pd.DataFrame({'birth_date':raw.Q5,'derived_age_floor':age_years,'valid_age_12_20':valid_age}),'01_age_audit.csv')

# 2 missingness.
miss=pd.DataFrame({'variable':features+['SCREEN_total'],'missing_n':[int(X[c].isna().sum()) for c in features]+[int(raw.SRAS.isna().sum())]})
miss['missing_pct']=100*miss.missing_n/len(raw); save(miss,'02_missingness.csv')
complete26=pd.concat([X,raw.SRAS.rename('SCREEN_total')],axis=1).notna().all(axis=1).sum()
(OUT/'02_missing_summary.json').write_text(json.dumps({'complete_cases_26':int(complete26),'network_positive_complete':872,'network_negative_complete':1843},indent=2))

# 3 reliability: alpha and corrected item-total correlations. Omega is added in R.
scales={
'SCREEN':[f'J{i}' for i in range(1,19)], 'PHQ-9':[f'P{i}' for i in range(1,10)], 'GAD-7':[f'G{i}' for i in range(1,8)],
'Mini-SPIN':[f'S{i}' for i in range(1,4)], 'ULS-3':[f'U{i}' for i in range(1,4)], 'Flourishing Scale':[f'F{i}' for i in range(1,9)],
'CD-RISC':['R1','R2','R3','R4','R5','R6'], 'FFTS':[f'SB{i}' for i in range(1,9)], 'NSSI':[f'N{i}' for i in range(1,13)],
'HPPQ':[f'FM{i}' for i in range(1,8)], 'Peer victimization':[f'B{i}' for i in range(1,9)], 'TASS':[f'FW{i}' for i in range(1,6)],
'SSS':[f'M{i}' for i in range(1,7)], 'MSPSS Family':['ZC3','ZC4','ZC8','ZC11'], 'MSPSS Friends':['ZC6','ZC7','ZC9','ZC12'], 'MSPSS Significant other':['ZC1','ZC2','ZC5','ZC10']}
reverse={'CD-RISC':['R2','R6'],'HPPQ':['FM3','FM5']}
def scored_items(name,cols):
 z=raw[cols].copy()
 for c in reverse.get(name,[]): z[c]=(z[c].min()+z[c].max())-z[c]
 return z
def alpha(z):
 z=z.dropna();k=z.shape[1];return k/(k-1)*(1-z.var(ddof=1).sum()/z.sum(1).var(ddof=1))
rels=[]; citc=[]
for name,cols in scales.items():
 z=scored_items(name,cols)
 rels.append({'scale':name,'items':len(cols),'n_complete':int(z.notna().all(1).sum()),'cronbach_alpha':alpha(z),'reverse_scored':','.join(reverse.get(name,[]))})
 for c in cols: citc.append({'scale':name,'item':c,'corrected_item_total_r':z[c].corr(z.drop(columns=c).sum(1,min_count=len(cols)-1))})
save(pd.DataFrame(rels),'03_reliability_alpha.csv');save(pd.DataFrame(citc),'03_corrected_item_total.csv')
pd.concat({k:scored_items(k,v) for k,v in scales.items()},axis=1).to_csv(OUT/'03_scored_items_for_omega.csv',index=False)

# 5 software/model details.
import sklearn, scipy, statsmodels, matplotlib
details={'python':sys.version,'platform':platform.platform(),'scikit_learn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'statsmodels':statsmodels.__version__,'matplotlib':matplotlib.__version__,'seed':SEED,'permutation_n_repeats':10,'permutation_dataset':'training-only 5-fold out-of-fold validation folds','svm_params':model.named_steps['model'].get_params(),'probability_calibration':'SVC(probability=True): libsvm internal Platt sigmoid scaling using internal 5-fold cross-validation; not CalibratedClassifierCV.'}
(OUT/'05_python_reproducibility.json').write_text(json.dumps(details,indent=2,default=str))

# 6 train/test comparability. Continuous SMD and binary gender SMD.
rows=[]
for c in features:
 a=X.iloc[tr][c];b=X.iloc[te][c]
 pooled=np.sqrt((a.var(ddof=1)+b.var(ddof=1))/2); smd=(b.mean()-a.mean())/pooled if pooled else 0
 rows.append({'variable':c,'train_n':a.notna().sum(),'train_mean':a.mean(),'train_sd':a.std(ddof=1),'test_n':b.notna().sum(),'test_mean':b.mean(),'test_sd':b.std(ddof=1),'SMD_test_minus_train':smd})
p1=y.iloc[tr].mean();p2=y.iloc[te].mean();smd=(p2-p1)/np.sqrt((p1*(1-p1)+p2*(1-p2))/2)
rows.append({'variable':'SCREEN_positive','train_n':len(tr),'train_mean':p1,'train_sd':np.sqrt(p1*(1-p1)),'test_n':len(te),'test_mean':p2,'test_sd':np.sqrt(p2*(1-p2)),'SMD_test_minus_train':smd})
save(pd.DataFrame(rows),'06_train_test_comparability.csv')

# 7 edges.
W1=pd.read_csv(BASE/'network_edges_group1.csv',index_col=0);W0=pd.read_csv(BASE/'network_edges_group0.csv',index_col=0)
edge_queries=[('NSSI','depression'),('helicopter_parenting','MSPSS_Family'),('social_anxiety','flourishing'),('resilience','fear_of_failure')]
save(pd.DataFrame([{'edge':a+'--'+b,'positive_weight':W1.loc[a,b],'negative_weight':W0.loc[a,b]} for a,b in edge_queries]),'07_requested_edges.csv')
(OUT/'07_edge_counts.json').write_text(json.dumps({'positive_nonzero':int(np.count_nonzero(np.triu(W1,1))),'negative_nonzero':int(np.count_nonzero(np.triu(W0,1))),'possible':300},indent=2))

# 8 calibration. Joint logistic recalibration with Wald CI.
eps=np.finfo(float).eps; logit=np.log(np.clip(p_test,eps,1-eps)/(1-np.clip(p_test,eps,1-eps)))
fit=sm.GLM(y_test,sm.add_constant(logit),family=sm.families.Binomial()).fit()
ci=fit.conf_int()
citl=sm.GLM(y_test,np.ones((len(y_test),1)),offset=logit,family=sm.families.Binomial()).fit()
citl_ci=citl.conf_int()
calpars=pd.DataFrame([
 {'parameter':'calibration_in_the_large_intercept_slope_fixed_1','estimate':citl.params[0],'CI95_low':citl_ci[0,0],'CI95_high':citl_ci[0,1]},
 {'parameter':'joint_calibration_intercept','estimate':fit.params[0],'CI95_low':ci[0,0],'CI95_high':ci[0,1]},
 {'parameter':'joint_calibration_slope','estimate':fit.params[1],'CI95_low':ci[1,0],'CI95_high':ci[1,1]},
]);save(calpars,'08_calibration_parameters.csv')
bins=pd.qcut(p_test,10,labels=False,duplicates='drop')+1
caltab=pd.DataFrame({'decile':bins,'probability':p_test,'outcome':y_test}).groupby('decile').agg(n=('outcome','size'),mean_predicted_probability=('probability','mean'),observed_positive_proportion=('outcome','mean')).reset_index();save(caltab,'08_calibration_deciles.csv')
num=np.sum((y_test-p_test)**2-p_test*(1-p_test));den=np.sqrt(np.sum((1-2*p_test)**2*p_test*(1-p_test)));z=num/den;pz=2*st.norm.sf(abs(z));(OUT/'08_spiegelhalter.json').write_text(json.dumps({'z':z,'p':pz},indent=2))
fig,ax=plt.subplots(figsize=(3.5,3.2));ax.plot([0,1],[0,1],ls='--',color='#777777',lw=1,label='Perfect calibration');ax.plot(caltab.mean_predicted_probability,caltab.observed_positive_proportion,'o-',color='#2878B5',lw=1.5,ms=4,label='SVM (deciles)');ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted probability',ylabel='Observed positive proportion');ax.legend(loc='upper left');fig.tight_layout();fig.savefig(OUT/'Figure_calibration.png',dpi=300,bbox_inches='tight');fig.savefig(OUT/'Figure_calibration.pdf',bbox_inches='tight');plt.close(fig)

# 9 DCA.
dca=[];n=len(y_test);prev=y_test.mean()
for t in np.round(np.arange(.05,.601,.01),2):
 pred=p_test>=t;tn,fp,fn,tp=confusion_matrix(y_test,pred).ravel();w=t/(1-t)
 dca.append({'threshold_probability':t,'svm_net_benefit':tp/n-fp/n*w,'treat_all_net_benefit':prev-(1-prev)*w,'treat_none_net_benefit':0,'TP':tp,'FP':fp,'FN':fn,'TN':tn})
dca=pd.DataFrame(dca);save(dca,'09_dca_values.csv')
better=(dca.svm_net_benefit>dca.treat_all_net_benefit)&(dca.svm_net_benefit>0)
(OUT/'09_dca_range.json').write_text(json.dumps({'thresholds_better_than_all_and_none':dca.loc[better,'threshold_probability'].tolist()},indent=2))
fig,ax=plt.subplots(figsize=(3.8,3.2));ax.plot(dca.threshold_probability,dca.svm_net_benefit,color='#2878B5',lw=1.6,label='SVM');ax.plot(dca.threshold_probability,dca.treat_all_net_benefit,color='#D95F02',lw=1.2,label='Treat all');ax.axhline(0,color='#777777',ls='--',lw=1,label='Treat none');ax.set(xlabel='Threshold probability',ylabel='Net benefit',xlim=(.05,.60));ax.legend();fig.tight_layout();fig.savefig(OUT/'Figure_DCA.png',dpi=300,bbox_inches='tight');fig.savefig(OUT/'Figure_DCA.pdf',bbox_inches='tight');plt.close(fig)

# 10 threshold metrics.
def metrics(th,label):
 pred=p_test>=th;tn,fp,fn,tp=confusion_matrix(y_test,pred).ravel()
 return {'rule':label,'threshold':th,'accuracy':accuracy_score(y_test,pred),'sensitivity':recall_score(y_test,pred),'specificity':tn/(tn+fp),'PPV':precision_score(y_test,pred,zero_division=0),'NPV':tn/(tn+fn),'F1':f1_score(y_test,pred),'TN':tn,'FP':fp,'FN':fn,'TP':tp}
fpr,tpr,thr=roc_curve(y_test,p_test);valid=np.isfinite(thr);fpr,tpr,thr=fpr[valid],tpr[valid],thr[valid]
youden=np.argmax(tpr-fpr)
def target_sens(target):
 candidates=np.where(tpr>=target)[0]
 i=candidates[np.argmax(1-fpr[candidates])] # highest specificity among thresholds reaching target
 return i
thresholds=[metrics(.5,'0.50'),metrics(thr[youden],'Youden'),metrics(thr[target_sens(.80)],'Sensitivity>=0.80'),metrics(thr[target_sens(.90)],'Sensitivity>=0.90')]
save(pd.DataFrame(thresholds),'10_threshold_metrics.csv')

# 11 SCREEN distribution and alternative outcomes.
score=raw.SRAS.astype(float)
desc={'n':score.notna().sum(),'mean':score.mean(),'sd':score.std(ddof=1),'median':score.median(),'q1':score.quantile(.25),'q3':score.quantile(.75),'min':score.min(),'max':score.max(),'skewness_bias_corrected':st.skew(score,bias=False),'excess_kurtosis_bias_corrected':st.kurtosis(score,bias=False)}
(OUT/'11_screen_distribution.json').write_text(json.dumps(desc,indent=2,default=float))
edges=list(range(15,96,5));hist=[]
for lo in edges[:-1]:
 hi=lo+4;hist.append({'score_interval':f'{lo}-{hi}','frequency':int(score.between(lo,hi).sum()),'percent':100*score.between(lo,hi).mean()})
save(pd.DataFrame(hist),'11_screen_histogram_5point.csv')
alts={'cutoff45':(score>=45).astype(int),'cutoff50':(score>=50).astype(int)}
# The empirical 80th percentile is 47; include all ties at the boundary.
alts['top20pct_score_ge47']=(score>=score.quantile(.80)).astype(int)
alt_summary=[];alt_top=[]
cv5=StratifiedKFold(5,shuffle=True,random_state=SEED)
for name,yy in alts.items():
 m=clone(model).fit(X.iloc[tr],yy.iloc[tr]);pp=m.predict_proba(X.iloc[te])[:,1]
 imps=[]
 for a,b in cv5.split(X.iloc[tr],yy.iloc[tr]):
  mm=clone(model).fit(X.iloc[tr[a]],yy.iloc[tr[a]])
  pi=permutation_importance(mm,X.iloc[tr[b]],yy.iloc[tr[b]],scoring='roc_auc',n_repeats=10,random_state=SEED,n_jobs=2)
  imps.append(pi.importances_mean)
 iv=np.mean(imps,axis=0);order=np.argsort(-iv)[:10]
 alt_summary.append({'analysis':name,'full_positive_n':int(yy.sum()),'full_positive_pct':100*yy.mean(),'test_positive_n':int(yy.iloc[te].sum()),'test_auc':roc_auc_score(yy.iloc[te],pp),'boundary_score':float(score[yy.eq(1)].min())})
 for rnk,j in enumerate(order,1):alt_top.append({'analysis':name,'rank':rnk,'variable':features[j],'importance':iv[j]})
save(pd.DataFrame(alt_summary),'11_alternative_cutoffs_summary.csv');save(pd.DataFrame(alt_top),'11_alternative_cutoffs_top10.csv')

# 12 EWM alternative normalization.
imp=pd.read_csv(BASE/'feature_importance.csv').set_index('feature').loc[features]
cen=pd.read_csv(BASE/'centrality_group1.csv').set_index('feature').loc[features]
def entropy_weight(z):
 z=np.asarray(z,float); z=np.maximum(z,1e-12); p=z/z.sum(0);e=-(p*np.log(p)).sum(0)/np.log(len(z));w=(1-e)/(1-e).sum();return w
ewsum=[];ewrank=[]
for method in ['rank','zshift']:
 if method=='rank':
  z=np.column_stack([pd.Series(imp.importance.values).rank(method='average').to_numpy()-1,pd.Series(cen.strength.values).rank(method='average').to_numpy()-1])/(len(features)-1)
 else:
  rawz=np.column_stack([(imp.importance.values-imp.importance.mean())/imp.importance.std(ddof=0),(cen.strength.values-cen.strength.mean())/cen.strength.std(ddof=0)])
  z=rawz-rawz.min(0)
 w=entropy_weight(z);scorec=z@w;order=np.argsort(-scorec)
 ewsum.append({'method':method,'importance_weight':w[0],'strength_weight':w[1]})
 for rnk,j in enumerate(order[:10],1): ewrank.append({'method':method,'rank':rnk,'variable':features[j],'score':scorec[j]})
save(pd.DataFrame(ewsum),'12_ewm_weights.csv');save(pd.DataFrame(ewrank),'12_ewm_top10.csv')

print('Python analyses complete:',OUT)

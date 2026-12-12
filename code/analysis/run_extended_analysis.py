from pathlib import Path
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import json, hashlib, warnings
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold,GridSearchCV
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.svm import SVC
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score,roc_auc_score
from sklearn.inspection import permutation_importance
SEED=20260911
r=Path(__file__).resolve().parents[2]
out=(r/'reruns/school_held_out').resolve();out.mkdir(parents=True,exist_ok=True)
a=pd.read_csv(r/'data/binary_cutoff41/analysis_data.csv')
groups=pd.read_csv(r/'data/school_held_out/supplemental_outcome_groups.csv')
assert np.array_equal(groups.row_index.to_numpy(), np.arange(len(a)))
y=groups.SCREEN_total.to_numpy(float)
yb=a.SCREEN_cutoff41.to_numpy(int)
assert np.array_equal((y>=41).astype(int),yb)
X=a.drop(columns='SCREEN_cutoff41');school=groups.school.to_numpy()
assert not groups.school.isna().any()
school_map={s:s for s in sorted(np.unique(school))}
checks={'row_index': 'zero-based order from the saved aligned outcome/school file'}
fold_rows=[];results=[];preds=[];imps=[]
for held in sorted(np.unique(school)):
 tr=np.flatnonzero(school!=held);te=np.flatnonzero(school==held)
 folds=list(KFold(5,shuffle=True,random_state=SEED).split(X.iloc[tr]))
 for j,(fit,valid) in enumerate(folds):
  assert not set(tr[fit]).intersection(tr[valid])
  for k in tr[valid]:fold_rows.append({'held_school':school_map[held],'inner_fold':j+1,'row_index':int(k)})
 for label,cols in [('full25',list(X)),('reduced22',[c for c in X if c not in ['social_anxiety','depression','anxiety']])]:
  xx=X[cols]
  # Fixed original SVM parameters; score-only discrimination avoids individual-level Platt calibration.
  svm=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler()),('model',SVC(C=1,kernel='linear',probability=False,random_state=SEED))])
  svm.fit(xx.iloc[tr],yb[tr]);scores=svm.decision_function(xx.iloc[te])
  auc=roc_auc_score(yb[te],scores)
  results.append(dict(task='classification',held_school=school_map[held],inputs=label,model='fixed_linear_SVM_C1',training_n=len(tr),test_n=len(te),test_positive_n=int(yb[te].sum()),AUC=auc))
  preds.extend(dict(task='classification',held_school=school_map[held],inputs=label,model='fixed_linear_SVM_C1',row_index=int(k),observed=int(yb[k]),prediction=float(v)) for k,v in zip(te,scores))
  print('school',school_map[held],label,'classification AUC',auc,flush=True)
  baseline=np.repeat(y[tr].mean(),len(te))
  if label=='full25':
   results.append(dict(task='continuous',held_school=school_map[held],inputs='none',model='training_mean',training_n=len(tr),test_n=len(te),MAE=mean_absolute_error(y[te],baseline),RMSE=np.sqrt(mean_squared_error(y[te],baseline)),R2=r2_score(y[te],baseline)))
  specs=[('ElasticNet',ElasticNet(max_iter=20000,random_state=SEED),{'model__alpha':[.01,.1,1,10],'model__l1_ratio':[.1,.5,.9]}),('HistGradientBoosting',HistGradientBoostingRegressor(random_state=SEED,max_iter=150,early_stopping=False),{'model__learning_rate':[.05,.1],'model__max_leaf_nodes':[7,15]})]
  fitted=[]
  for name,model,grid in specs:
   pipe=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler()),('model',model)])
   search=GridSearchCV(pipe,grid,cv=folds,scoring='neg_mean_absolute_error',n_jobs=2,error_score='raise').fit(xx.iloc[tr],y[tr])
   pp=search.predict(xx.iloc[te]);fitted.append((name,search,pp))
   results.append(dict(task='continuous',held_school=school_map[held],inputs=label,model=name,training_n=len(tr),test_n=len(te),MAE=mean_absolute_error(y[te],pp),RMSE=np.sqrt(mean_squared_error(y[te],pp)),R2=r2_score(y[te],pp),inner_CV_MAE=-search.best_score_,parameters=json.dumps(search.best_params_)))
   preds.extend(dict(task='continuous',held_school=school_map[held],inputs=label,model=name,row_index=int(k),observed=float(y[k]),prediction=float(v)) for k,v in zip(te,pp))
   pd.DataFrame(search.cv_results_).to_csv(out/f'{school_map[held]}_{label}_{name}_grid.csv',index=False)
   # Attribution on the outer held-school data; never used to change fitting or feature set.
   pi=permutation_importance(search,xx.iloc[te],y[te],scoring='neg_mean_absolute_error',n_repeats=30,random_state=SEED,n_jobs=2)
   for c,v,sd in zip(cols,pi.importances_mean,pi.importances_std):imps.append(dict(held_school=school_map[held],inputs=label,model=name,feature=c,MAE_increase=float(v),permutation_SD=float(sd)))
   print('school',school_map[held],label,name,'MAE',mean_absolute_error(y[te],pp),'R2',r2_score(y[te],pp),flush=True)
  selected=max(fitted,key=lambda z:z[1].best_score_)
  name,search,pp=selected
  results.append(dict(task='continuous',held_school=school_map[held],inputs=label,model='inner_selected_'+name,training_n=len(tr),test_n=len(te),MAE=mean_absolute_error(y[te],pp),RMSE=np.sqrt(mean_squared_error(y[te],pp)),R2=r2_score(y[te],pp),inner_CV_MAE=-search.best_score_))
 pd.DataFrame(results).to_csv(out/'leave_school_out_performance.csv',index=False)
 pd.DataFrame(preds).to_csv(out/'leave_school_out_predictions.csv',index=False)
 pd.DataFrame(imps).to_csv(out/'continuous_importance_by_school.csv',index=False)
pd.DataFrame(fold_rows).to_csv(out/'inner_individual_folds.csv',index=False)
profile=pd.DataFrame({'school':[school_map[s] for s in school],'positive':yb,'SCREEN':y})
profile.groupby('school').agg(n=('positive','size'),positive_n=('positive','sum'),SCREEN_mean=('SCREEN','mean'),SCREEN_SD=('SCREEN','std')).to_csv(out/'school_profile.csv')
pd.DataFrame({'row_index':np.arange(len(a)),'SCREEN_total':y,'school':[school_map[s] for s in school]}).to_csv(out/'supplemental_outcome_groups.csv',index=False)
manifest={'seed':SEED,'base':'supplied CSV values unchanged','row_alignment_checks':checks,'school_n':len(school_map),'outer_validation':'leave one of two observed schools out','inner_validation':'five folds grouped by recorded school/class code','classification':'fixed original linear SVM C=1; uncalibrated decision-score AUC only; no six-algorithm selection','continuous':'training mean plus ElasticNet and histogram gradient boosting; train-only group CV MAE tuning; inner-selected model also reported','importance':'held-school MAE increase; 30 permutations; permutation SD is not a CI','limitations':['Only two observed schools; no school-population confidence interval.','Recorded class codes may repeat across grades; no claim of 32 unique classrooms.','Previously examined data; revision internal cross-school assessment, not independent external validation.','Original predictor scoring retained pending author instruction.'],'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [r/'data/binary_cutoff41/analysis_data.csv',r/'data/school_held_out/supplemental_outcome_groups.csv']}}
manifest.pop('recorded_school_class_group_n',None)
manifest['inner_validation']='five individual folds within the training school; no classroom identifiers used'
manifest['continuous']='training mean plus ElasticNet and histogram gradient boosting; train-only individual CV MAE tuning; school-separated outer validation'
manifest['limitations']=['Only two observed schools; no school-population confidence interval.','Author states class identifiers were not collected; classroom dependence cannot be addressed in inner tuning.','Previously examined data; revision internal cross-school assessment, not independent external validation.','Original predictor scoring retained as explicitly requested by the author.']
(out/'extended_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print('EXTENDED_ANALYSIS_COMPLETE',flush=True)

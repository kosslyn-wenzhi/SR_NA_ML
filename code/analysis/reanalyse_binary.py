import os
import argparse
os.environ['OMP_NUM_THREADS'] = '2'
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, precision_score, brier_score_loss, confusion_matrix
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/binary_cutoff41')
parser.add_argument('--output', type=Path, default=ROOT / 'reruns/binary_cutoff41')
args = parser.parse_args()
OUT = args.output
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20260911
data = pd.read_csv(args.data_dir / 'analysis_data.csv')
y = data.pop('SCREEN_cutoff41').astype(int)
X = data.replace([np.inf, -np.inf], np.nan)
assert X.shape == (2742, 25)
assert y.sum() == 887
data = X.copy()
data.insert(0, 'SCREEN_cutoff41', y)
data.to_csv(OUT / 'analysis_data.csv', index=False)
tr, te = train_test_split(np.arange(len(y)), test_size=.3, stratify=y, random_state=SEED)
np.savez(OUT / 'split_indices.npz', training=tr, test=te)
cv = StratifiedKFold(10, shuffle=True, random_state=SEED)
specs = {
 'Random forest': (RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1), {'model__max_depth':[10,None], 'model__min_samples_leaf':[1,3]}),
 'Hist gradient boosting': (HistGradientBoostingClassifier(random_state=SEED), {'model__max_iter':[100,200], 'model__learning_rate':[.05,.1]}),
 'Support vector machine': (SVC(probability=True, random_state=SEED), {'model__C':[.1,1,10], 'model__kernel':['rbf','linear']}),
 'Multilayer perceptron': (MLPClassifier(max_iter=1000, early_stopping=True, random_state=SEED), {'model__hidden_layer_sizes':[(50,),(100,),(50,50)], 'model__alpha':[.0001,.01]}),
 'LightGBM': (LGBMClassifier(random_state=SEED, n_jobs=1, verbosity=-1), {'model__n_estimators':[100,300], 'model__num_leaves':[15,31]}),
 'K-nearest neighbors': (KNeighborsClassifier(), {'model__n_neighbors':[5,15,35], 'model__weights':['uniform','distance']})
}
models, rows, predictions = {}, [], []
for name,(est,grid) in specs.items():
 pipe = Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler()),('model',est)])
 search = GridSearchCV(pipe,grid,cv=cv,scoring='roc_auc',n_jobs=2,refit=True)
 search.fit(X.iloc[tr],y.iloc[tr])
 m = models[name] = search.best_estimator_
 p = m.predict_proba(X.iloc[te])[:,1]; pred = (p>=.5).astype(int)
 tn,fp,fn,tp = confusion_matrix(y.iloc[te],pred).ravel()
 rows.append(dict(model=name,cv_auc=search.best_score_,test_auc=roc_auc_score(y.iloc[te],p),accuracy=accuracy_score(y.iloc[te],pred),sensitivity=recall_score(y.iloc[te],pred),specificity=tn/(tn+fp),PPV=precision_score(y.iloc[te],pred,zero_division=0),brier=brier_score_loss(y.iloc[te],p),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),parameters=str(search.best_params_)))
 predictions.append(pd.DataFrame({'row_index':te,'observed':y.iloc[te].values,'probability':p,'model':name}))
 pd.DataFrame(rows).to_csv(OUT/'model_performance.csv',index=False)
 print(name, rows[-1], flush=True)
best_name = max(rows,key=lambda r:r['cv_auc'])['model']
best = models[best_name]
joblib.dump(best,OUT/'best_model.joblib')
pd.concat(predictions).to_csv(OUT/'test_predictions.csv',index=False)
# Training-only out-of-fold permutation ranking; test set remains untouched.
importance = []
for train,valid in StratifiedKFold(5,shuffle=True,random_state=SEED).split(X.iloc[tr],y.iloc[tr]):
 from sklearn.base import clone
 m = clone(best).fit(X.iloc[tr[train]],y.iloc[tr[train]])
 pi = permutation_importance(m,X.iloc[tr[valid]],y.iloc[tr[valid]],scoring='roc_auc',n_repeats=10,random_state=SEED,n_jobs=2)
 importance.append(pi.importances_mean)
imp = pd.DataFrame({'feature':X.columns,'importance':np.mean(importance,axis=0),'fold_sd':np.std(importance,axis=0,ddof=1)}).sort_values('importance',ascending=False)
imp.to_csv(OUT/'feature_importance.csv',index=False)
summary = {'best_model':best_name,'selection':'training 10-fold CV AUC','training_n':len(tr),'test_n':len(te),'training_positive':int(y.iloc[tr].sum()),'test_positive':int(y.iloc[te].sum()),'importance':'training-only 5-fold out-of-fold permutation AUC loss; 10 repeats','grid':'compact prespecified grids, not full reference grids','predictor_n':X.shape[1]}
(OUT/'ml_summary.json').write_text(json.dumps(summary,indent=2))
print(summary,flush=True)

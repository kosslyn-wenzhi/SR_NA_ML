from pathlib import Path
exec(Path(__file__).with_name('reanalyse_binary.py').read_text().split('models, rows, predictions = {}, [], []')[0])
from sklearn.base import clone
from scipy.stats import mannwhitneyu
best = joblib.load(OUT/'best_model.joblib')
imp = pd.read_csv(OUT/'feature_importance.csv')
ordered = imp.feature.tolist()
rows = []
for k in range(1,len(ordered)+1):
 cols = ordered[:k]
 scores = []
 for a,b in StratifiedKFold(5,shuffle=True,random_state=SEED).split(X.iloc[tr],y.iloc[tr]):
  m = clone(best).fit(X.iloc[tr[a]][cols],y.iloc[tr[a]])
  scores.append(roc_auc_score(y.iloc[tr[b]],m.predict_proba(X.iloc[tr[b]][cols])[:,1]))
 rows.append({'n_features':k,'added_feature':cols[-1],'cv_auc_mean':np.mean(scores),'cv_auc_sd':np.std(scores,ddof=1)})
pd.DataFrame(rows).to_csv(OUT/'cumulative_cv_auc.csv',index=False)
p = best.predict_proba(X.iloc[te])[:,1]
rng = np.random.default_rng(SEED)
aucs = []
for _ in range(2000):
 idx = rng.integers(0,len(te),len(te))
 if len(np.unique(y.iloc[te].values[idx]))==2:
  aucs.append(roc_auc_score(y.iloc[te].values[idx],p[idx]))
(OUT/'auc_interval.json').write_text(json.dumps({'model':json.loads((OUT/'ml_summary.json').read_text())['best_model'],'test_auc':roc_auc_score(y.iloc[te],p),'CI95':np.quantile(aucs,[.025,.975]).tolist(),'bootstrap_n':len(aucs)},indent=2))
descs = []
for col in X.columns:
 a = X.loc[y==0,col].dropna(); b = X.loc[y==1,col].dropna()
 descs.append({'feature':col,'n_negative':len(a),'n_positive':len(b),'negative_mean':a.mean(),'positive_mean':b.mean(),'negative_sd':a.std(),'positive_sd':b.std(),'negative_median':a.median(),'positive_median':b.median(),'p_MannWhitney':mannwhitneyu(a,b).pvalue})
pd.DataFrame(descs).to_csv(OUT/'group_descriptive.csv',index=False)
# EWM integrates classifier importance with raw strength in the positive group.
# The negative network remains a comparison, not an average in the primary EWM.
central = pd.read_csv(ROOT/'data/binary_cutoff41/centrality_group1.csv')
ewm = imp.merge(central,on='feature',validate='one_to_one')
def norm(z):
 z = np.asarray(z,float)
 if np.ptp(z)==0: return np.ones_like(z)
 return np.maximum((z-z.min())/np.ptp(z),1e-12)
for method in ['reference_minmax','nonnegative_importance']:
 v = ewm.importance.values if method=='reference_minmax' else np.maximum(ewm.importance.values,0)
 z = np.column_stack([norm(v),norm(ewm.strength)])
 proportions = z/z.sum(axis=0)
 entropy = -(proportions*np.log(proportions)).sum(axis=0)/np.log(len(ewm))
 weights = (1-entropy)/(1-entropy).sum()
 table = ewm.copy()
 table['importance_norm']=z[:,0];table['strength_norm']=z[:,1]
 table['importance_weight']=weights[0];table['strength_weight']=weights[1]
 table['importance_component']=z[:,0]*weights[0];table['network_component']=z[:,1]*weights[1]
 table['composite']=table.importance_component+table.network_component
 table.sort_values('composite',ascending=False).to_csv(OUT/f'EWM_{method}.csv',index=False)
 print(method,'weights',weights,flush=True)
print('Downstream completed',flush=True)

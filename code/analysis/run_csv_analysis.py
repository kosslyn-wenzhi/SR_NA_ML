"""CSV-based baseline audit and SVM input sensitivity; never writes to source.

This revision analysis preserves the supplied scores and original random split.
It does not correct scoring, repeat six-algorithm selection, or assess clustering.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
from pathlib import Path
import argparse
import hashlib
import json
import platform
import warnings

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (roc_auc_score, accuracy_score, recall_score,
    precision_score, brier_score_loss, confusion_matrix)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 20260911
DROP = ['social_anxiety', 'depression', 'anxiety']
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / 'data/binary_cutoff41'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measures(y, p):
    pred = (p >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(test_auc=roc_auc_score(y, p),
        accuracy=accuracy_score(y, pred), sensitivity=recall_score(y, pred),
        specificity=tn / (tn + fp), PPV=precision_score(y, pred, zero_division=0),
        brier=brier_score_loss(y, p), TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, default=ROOT / 'reruns/input_omission')
    args = parser.parse_args()
    src, out = args.source.resolve(), args.output.resolve()
    if out == src or src in out.parents or out == src.parent or src.parent in out.parents:
        raise ValueError('Output must be outside the original research folder.')
    out.mkdir(parents=True, exist_ok=True)
    source_paths = [src / n for n in ['analysis_data.csv', 'split_indices.npz',
        'model_performance.csv', 'test_predictions.csv', 'feature_importance.csv',
        'centrality_group1.csv', 'EWM_reference_minmax.csv', 'code_final/reanalyse_binary.py']]
    before = {str(p): {'sha256': digest(p), 'size': p.stat().st_size,
        'mtime_ns': p.stat().st_mtime_ns} for p in source_paths}
    d = pd.read_csv(src / 'analysis_data.csv')
    target = 'SCREEN_cutoff41'
    assert d.shape == (2742, 26) and d.columns.is_unique
    assert d[target].isin([0, 1]).all() and d[target].sum() == 887
    y = d[target].astype(int)
    X = d.drop(columns=target)
    assert all(pd.api.types.is_numeric_dtype(X[c]) for c in X)
    assert not np.isinf(X.to_numpy()).any()
    split = np.load(src / 'split_indices.npz', allow_pickle=False)
    tr, te = split['training'], split['test']
    assert not set(tr).intersection(te) and sorted(np.r_[tr, te]) == list(range(len(d)))
    expected_tr, expected_te = train_test_split(np.arange(len(y)), test_size=.3,
        stratify=y, random_state=SEED)
    assert np.array_equal(tr, expected_tr) and np.array_equal(te, expected_te)
    pd.DataFrame({'row_index': np.arange(len(d)),
        'partition': np.where(np.isin(np.arange(len(d)), tr), 'training', 'test'),
        'observed': y}).to_csv(out / 'original_split.csv', index=False)
    desc = X.describe(percentiles=[.01, .25, .5, .75, .99]).T
    desc['missing_n'] = X.isna().sum()
    desc['missing_pct'] = 100 * X.isna().mean()
    desc['unique_nonmissing_n'] = X.nunique()
    desc.to_csv(out / 'predictor_audit.csv', index_label='feature')
    audit = dict(n=len(d), predictor_n=X.shape[1], positive_n=int(y.sum()),
        positive_pct=float(100*y.mean()), training_n=len(tr), test_n=len(te),
        training_positive_n=int(y.iloc[tr].sum()), test_positive_n=int(y.iloc[te].sum()),
        missing_cells=int(X.isna().sum().sum()), rows_with_missing=int(X.isna().any(axis=1).sum()),
        duplicated_complete_rows=int(d.duplicated().sum()),
        duplicated_predictor_rows=int(X.duplicated().sum()),
        nonfinite_infinity_n=int(np.isinf(X.to_numpy()).sum()),
        continuous_screen_in_csv=False, school_or_class_in_csv=False,
        scoring_policy='Use supplied CSV values unchanged; no exclusions or scoring correction.')
    (out / 'data_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')

    # Independently recalculate the six stored holdout results; no model loading.
    original_preds = pd.read_csv(src / 'test_predictions.csv')
    original_metrics = pd.read_csv(src / 'model_performance.csv').set_index('model')
    checks = []
    for name, g in original_preds.groupby('model', sort=False):
        assert len(g) == len(te) and not g.row_index.duplicated().any()
        assert set(g.row_index) == set(te)
        assert np.array_equal(g.observed.to_numpy(), y.iloc[g.row_index].to_numpy())
        assert g.probability.between(0, 1).all()
        recalculated = measures(g.observed.to_numpy(), g.probability.to_numpy())
        for metric, value in recalculated.items():
            difference = float(value-original_metrics.loc[name, metric])
            checks.append(dict(model=name, metric=metric, recalculated=value,
                recorded=original_metrics.loc[name, metric], difference=difference))
            assert abs(difference) < 1e-12, (name, metric, difference)
    pd.DataFrame(checks).to_csv(out / 'stored_metrics_verification.csv', index=False)
    print('Audit passed: sample, original split, and stored six-model metrics.', flush=True)

    cv10 = list(StratifiedKFold(10, shuffle=True, random_state=SEED).split(X.iloc[tr], y.iloc[tr]))
    cv5 = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X.iloc[tr], y.iloc[tr]))
    assignments = []
    for purpose, folds in [('tuning_10fold', cv10), ('importance_5fold', cv5)]:
        for fold, (fit, valid) in enumerate(folds, 1):
            assert not set(fit).intersection(valid)
            for idx in valid:
                assignments.append(dict(purpose=purpose, fold=fold, row_index=int(tr[idx])))
    pd.DataFrame(assignments).to_csv(out / 'training_folds.csv', index=False)

    results, all_predictions, fitted = [], [], {}
    warning_records = []
    feature_sets = {'full25': list(X.columns),
        'reduced22': [c for c in X if c not in DROP]}
    for label, features in feature_sets.items():
        xx = X[features]
        pipe = Pipeline([('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler()), ('model', SVC(probability=True, random_state=SEED))])
        search = GridSearchCV(pipe,
            {'model__C': [.1, 1, 10], 'model__kernel': ['rbf', 'linear']},
            cv=cv10, scoring='roc_auc', n_jobs=2, refit=True, error_score='raise')
        print(f'Fitting {label}: same six SVM configurations and ten training folds.', flush=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            search.fit(xx.iloc[tr], y.iloc[tr])
        warning_records.extend({'stage': label, 'category': str(w.category.__name__),
            'message': str(w.message)} for w in caught)
        p = search.predict_proba(xx.iloc[te])[:, 1]
        row = dict(specification=label, predictor_n=len(features),
            training_n=len(tr), test_n=len(te), best_training_cv_auc=search.best_score_,
            parameters=json.dumps(search.best_params_, sort_keys=True), **measures(y.iloc[te], p))
        results.append(row)
        fitted[label] = search.best_estimator_
        pd.DataFrame(search.cv_results_).to_csv(out / f'{label}_grid_search.csv', index=False)
        all_predictions.append(pd.DataFrame({'specification': label, 'row_index': te,
            'observed': y.iloc[te].to_numpy(), 'probability': p,
            'decision_function': search.decision_function(xx.iloc[te])}))
        pd.DataFrame(results).to_csv(out / 'svm_full_vs_reduced.csv', index=False)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    predictions = pd.concat(all_predictions, ignore_index=True)
    predictions.to_csv(out / 'holdout_predictions.csv', index=False)
    baseline = original_preds[original_preds.model.eq('Support vector machine')].set_index('row_index')
    reproduced = predictions[predictions.specification.eq('full25')].set_index('row_index')
    discrepancy = float(np.max(np.abs(reproduced.probability-baseline.probability)))
    comparison = {key: float(results[1][key]-results[0][key])
        for key in ['test_auc', 'brier', 'accuracy', 'sensitivity', 'specificity', 'PPV']}
    comparison['direction'] = 'reduced22 minus full25'
    comparison['full25_max_probability_difference_vs_stored'] = discrepancy
    comparison['full25_best_parameters_match_stored'] = (
        json.loads(results[0]['parameters']) == {'model__C': 1, 'model__kernel': 'linear'})
    (out / 'comparison.json').write_text(json.dumps(comparison, indent=2), encoding='utf-8')

    # Training-validation permutation importance only for the newly fitted reduced model.
    # Hyperparameters are selected on all training data, just as in the source.
    # This is descriptive attribution, not a nested performance estimate or CI.
    columns = feature_sets['reduced22']
    fold_importance, repeat_rows = [], []
    for fold, (fit, valid) in enumerate(cv5, 1):
        xx = X[columns]
        m = clone(fitted['reduced22']).fit(xx.iloc[tr[fit]], y.iloc[tr[fit]])
        pi = permutation_importance(m, xx.iloc[tr[valid]], y.iloc[tr[valid]],
            scoring='roc_auc', n_repeats=10, random_state=SEED, n_jobs=2)
        fold_importance.append(pi.importances_mean)
        for j, c in enumerate(columns):
            for repeat, loss in enumerate(pi.importances[j], 1):
                repeat_rows.append(dict(fold=fold, feature=c, repeat=repeat, auc_loss=float(loss)))
        print(f'Reduced-model training-validation importance: fold {fold}/5 complete.', flush=True)
    reduced_importance = pd.DataFrame({'feature': columns,
        'importance': np.mean(fold_importance, axis=0),
        'fold_sd': np.std(fold_importance, axis=0, ddof=1)}).sort_values('importance', ascending=False)
    reduced_importance.insert(0, 'rank', np.arange(1, len(columns)+1))
    reduced_importance.to_csv(out / 'reduced22_training_importance.csv', index=False)
    pd.DataFrame(repeat_rows).to_csv(out / 'reduced22_importance_repeats.csv', index=False)
    (out / 'warnings.json').write_text(json.dumps(warning_records, indent=2), encoding='utf-8')

    after = {str(p): {'sha256': digest(p), 'size': p.stat().st_size,
        'mtime_ns': p.stat().st_mtime_ns} for p in source_paths}
    assert before == after, 'An input changed during analysis; check source provenance.'
    manifest = dict(seed=SEED, source=before, source_inputs_unchanged=True,
        script_sha256=digest(Path(__file__)),
        versions=dict(python=platform.python_version(), sklearn=sklearn.__version__,
            numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__),
        features=feature_sets, dropped=DROP,
        method='SVM-only input sensitivity; matched original random split, preprocessing and SVM grid.',
        limitations=['Scores retained despite known batch scoring concerns.',
            'No group-aware validation: CSV lacks school/class identifiers.',
            'No continuous-outcome analysis: CSV contains only SCREEN_cutoff41.',
            'Existing holdout has been examined before this revision; not new external validation.',
            'Native SVC probability calibration follows the original individual-level procedure.',
            'Importance fold SD is descriptive, not a confidence interval.',
            'No six-algorithm reselection; comparison is conditional on the SVM family.',
            'No claim that removing three inputs eliminates common-method bias.'])
    (out / 'analysis_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    f, reduced = results
    top = '\n'.join(f"- {row.feature}: {row.importance:.6f}" for row in reduced_importance.head(10).itertuples())
    report = f'''# CSV 起点分析记录

本轮依据作者“从整理好的 CSV 开始”的指示，保留 CSV 全部取值。
输入：`{src / 'analysis_data.csv'}`。原目录中的输入文件哈希、大小和修改时间在运行前后一致。

## 数据与原结果核对

- {len(d)} 人；25 个预测变量；SCREEN≥41 阳性 {int(y.sum())} 人（{100*y.mean():.2f}%）。
- 训练 {len(tr)} 人，测试 {len(te)} 人；原划分与原种子重新生成的划分完全一致。
- 预测变量缺失共 {audit['missing_cells']} 个单元格，涉及 {audit['rows_with_missing']} 人；未删除样本，训练折内中位数插补。
- 六种模型已存储的测试预测均与结局逐行对应；AUC、Brier、准确率、灵敏度、特异度、PPV及混淆矩阵均复算通过。
- 本次完整 SVM 与已存储 SVM 的测试概率最大绝对差为 {discrepancy:.12g}。
- 缺失和分布明细见 predictor_audit.csv。完全相同行不自动等于重复受试者，本轮不删除。

## 完整与症状输入剔除对照

两组使用相同原始训练／测试划分、相同训练内10折、相同6组SVM候选参数。
每组均重新拟合；插补和标准化在各训练折内部完成。只对SVM进行比较，不重新选择六种算法。
剔除项：social_anxiety、depression、anxiety。

| 指标 | 完整25变量 | 剔除后22变量 | 差值（22−25） |
|---|---:|---:|---:|
| 测试AUC | {f['test_auc']:.6f} | {reduced['test_auc']:.6f} | {comparison['test_auc']:+.6f} |
| 测试Brier | {f['brier']:.6f} | {reduced['brier']:.6f} | {comparison['brier']:+.6f} |
| 灵敏度（阈值.50） | {f['sensitivity']:.6f} | {reduced['sensitivity']:.6f} | {comparison['sensitivity']:+.6f} |
| 特异度（阈值.50） | {f['specificity']:.6f} | {reduced['specificity']:.6f} | {comparison['specificity']:+.6f} |

完整模型最佳配置：{f['parameters']}；22变量最佳配置：{reduced['parameters']}。
所有候选参数结果保存在各自的 grid_search.csv，测试预测保存在 holdout_predictions.csv。
这是一项本次修订新增的、基于原个体随机留出的描述性输入敏感性分析。
没有给出忽略班级聚类的普通个体bootstrap置信区间，也不作差异显著性或等效性结论。

## 22变量模型的重要性前十

训练内5折验证集置换AUC损失，重复10次。保留负值；fold_sd仅为折间描述性波动。
参数已由完整训练集选定，因此这些归因不是完全嵌套的模型选择评估。

{top}

## 解释与后续依赖

对照说明完整模型对三个同期心理症状输入的依赖程度，不能量化共同方法偏差，也不支持因果解释。
保留心理弹性和直升机教养的原CSV分数意味着既有计分疑点仍然存在；这些结果需在计分问题最终处理后判断是否更新。
CSV没有连续SCREEN总分和学校／班级字段。连续分析和分组验证尚未实施，需要从原始资料核实对应关系后补充这些字段。
本轮没有改写正文、补充材料或审稿回复，也没有修改原研究目录。

复现命令：`python3 run_csv_analysis.py`。软件版本、种子、输入哈希和边界见 analysis_manifest.json。
'''
    (out / 'analysis_report_zh.md').write_text(report, encoding='utf-8')
    print('Finished; source input hashes and timestamps unchanged.', flush=True)


if __name__ == '__main__':
    main()

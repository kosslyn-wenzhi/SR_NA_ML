suppressPackageStartupMessages({library(bootnet); library(qgraph)})

# Revision analysis: retain the supplied CSV scores and never write to source.
root = dirname(dirname(dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value=TRUE)[1])))))
out = file.path(root,'reruns','full_sample_network')
dir.create(out, recursive=TRUE, showWarnings=FALSE)
d = read.csv(file.path(root, 'data', 'binary_cutoff41', 'analysis_data.csv'), check.names=FALSE)
vars = setdiff(names(d), 'SCREEN_cutoff41')
stopifnot(nrow(d) == 2742, length(vars) == 25)
x = d[complete.cases(d[vars]), vars, drop=FALSE]
stopifnot(nrow(x) == 2715)

net = estimateNetwork(x, default='EBICglasso', tuning=.5, corMethod='cor',
    corArgs=list(method='spearman', use='pairwise.complete.obs'))
W = net$graph
stopifnot(isTRUE(all.equal(W, t(W), check.attributes=FALSE)))
centrality = data.frame(feature=vars, strength=rowSums(abs(W)),
    expected_influence=rowSums(W))
centrality$strength_rank = rank(-centrality$strength, ties.method='min')
write.csv(centrality, file.path(out, 'full_sample_network_centrality.csv'), row.names=FALSE)
write.csv(W, file.path(out, 'full_sample_network_edges.csv'))
write.csv(data.frame(n=nrow(x), nodes=ncol(x),
    nonzero_edges=sum(W[upper.tri(W)] != 0),
    global_strength=sum(abs(W[upper.tri(W)]))),
    file.path(out, 'full_sample_network_summary.csv'), row.names=FALSE)

imp = read.csv(file.path(root, 'data', 'binary_cutoff41', 'feature_importance.csv'))
positive = read.csv(file.path(root, 'data', 'binary_cutoff41', 'centrality_group1.csv'))
negative = read.csv(file.path(root, 'data', 'binary_cutoff41', 'centrality_group0.csv'))
tab = merge(imp, centrality, by='feature')
tab = merge(tab, positive[c('feature', 'strength')], by='feature',
    suffixes=c('_full', '_positive'))
tab = merge(tab, negative[c('feature', 'strength')], by='feature')
names(tab)[names(tab) == 'strength'] = 'strength_negative'
stopifnot(nrow(tab) == 25, !anyDuplicated(tab$feature))

mm = function(v) {
    stopifnot(all(is.finite(v)), max(v) > min(v))
    (v-min(v))/(max(v)-min(v))
}
ewm = function(a, b) {
    z = cbind(mm(a), mm(b))
    # Epsilon affects entropy calculation only; scores use actual min-max values.
    entropy_z = pmax(z, 1e-12)
    p = sweep(entropy_z, 2, colSums(entropy_z), '/')
    e = -colSums(p*log(p))/log(nrow(z))
    w = (1-e)/sum(1-e)
    list(weights=w, score=as.vector(z %*% w))
}
old = ewm(tab$importance, tab$strength_positive)
new = ewm(tab$importance, tab$strength_full)
tab$importance_rank = rank(-tab$importance, ties.method='min')
tab$positive_strength_rank = rank(-tab$strength_positive, ties.method='min')
tab$negative_strength_rank = rank(-tab$strength_negative, ties.method='min')
tab$positive_composite = old$score
tab$full_composite = new$score
tab$positive_composite_rank = rank(-old$score, ties.method='min')
tab$full_composite_rank = rank(-new$score, ties.method='min')
write.csv(tab, file.path(out, 'importance_network_comparison.csv'), row.names=FALSE)
weights = data.frame(network=c('positive', 'full'),
    importance_weight=c(old$weights[1], new$weights[1]),
    strength_weight=c(old$weights[2], new$weights[2]))
write.csv(weights, file.path(out, 'network_source_entropy_weights.csv'), row.names=FALSE)

scan = do.call(rbind, lapply(seq(0, 1, .05), function(w) {
    s = w*mm(tab$importance) + (1-w)*mm(tab$strength_positive)
    data.frame(ML_weight=w, feature=tab$feature, score=s,
        rank=rank(-s, ties.method='min'))
}))
write.csv(scan, file.path(out, 'fixed_weight_scan.csv'), row.names=FALSE)
capture.output(sessionInfo(), file=file.path(out, 'network_revision_session.txt'))
cat('FULL_SAMPLE_NETWORK_AND_WEIGHT_SCAN_COMPLETE', nrow(x), 'complete cases')
print(centrality[order(centrality$strength_rank), ][1:10, ])
print(weights)

# Descriptive network comparisons only. No independent-groups NCT is applied
# to a full-sample network and its overlapping outcome-defined subgroups.
# Neither these network estimates nor the original NCT correct clustering.

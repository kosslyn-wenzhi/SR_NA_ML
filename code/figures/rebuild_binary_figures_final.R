suppressPackageStartupMessages({
  library(qgraph)
  library(bootnet)
  library(ggplot2)
  library(gridExtra)
})

root <- dirname(dirname(dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value=TRUE)[1])))))
bin <- file.path(root, 'data', 'binary_cutoff41')
fig <- file.path(root, 'figure_exports', 'r_figures')
dir.create(fig, showWarnings = FALSE, recursive = TRUE)

key <- read.csv(file.path(bin, 'table_figure_abbreviation_key_25.csv'), stringsAsFactors = FALSE)
imp <- read.csv(file.path(bin, 'feature_importance.csv'), stringsAsFactors = FALSE)
cum <- read.csv(file.path(bin, 'cumulative_cv_auc.csv'), stringsAsFactors = FALSE)
perf <- read.csv(file.path(bin, 'model_performance.csv'), stringsAsFactors = FALSE)
ewm <- read.csv(file.path(bin, 'EWM_reference_minmax.csv'), stringsAsFactors = FALSE)
nets <- readRDS(file.path(bin, 'network_objects.rds'))

abbr <- setNames(key$abbreviation, key$feature)
pretty <- setNames(key$label, key$feature)
imp <- merge(imp, cum[, c('added_feature','cv_auc_mean','cv_auc_sd')], by.x='feature', by.y='added_feature', all.x=TRUE)
imp <- imp[match(cum$added_feature, imp$feature), ]
imp$rank <- seq_len(nrow(imp))
imp$abbreviation <- unname(abbr[imp$feature])
write.csv(imp, file.path(fig, 'Table4_feature_importance_cumulative_AUC.csv'), row.names=FALSE)
write.csv(perf, file.path(fig, 'Table3_machine_learning_performance.csv'), row.names=FALSE)

# Figure 2: the supplied reference style, with bars and a true secondary AUC axis.
png(file.path(fig, 'Figure2_importance_cumulative_AUC.png'), width=3000, height=1800, res=300)
par(mar=c(7.5, 5, 2, 5), family='sans')
cols <- colorRampPalette(c('#183A67', '#F2F7FB'))(nrow(imp))
bp <- barplot(imp$importance, names.arg=imp$abbreviation, las=2, col=cols, border=NA,
              ylab='Permutation importance (decrease in AUC)', cex.names=.75)
for (i in seq_along(bp)) text(bp[i], imp$importance[i] + .0007, sprintf('%.3f', imp$importance[i]), cex=.55)
par(new=TRUE)
plot(bp, imp$cv_auc_mean, type='o', pch=16, lwd=2, col='#C64E4E', axes=FALSE, xlab='', ylab='', ylim=c(.76,.89))
axis(4, at=seq(.76,.89,.02), las=1)
mtext('Cumulative cross-validated AUC', side=4, line=3)
dev.off()

# Figure 3: two networks with a common layout and reference colors.
features <- key$feature
labs <- unname(abbr[features])
domain <- ifelse(key$domain == 'Physiological/lifestyle', 'Physiological/lifestyle',
                 ifelse(key$domain == 'Psychological', 'Psychological', 'Social/academic'))
groups <- split(seq_along(features), domain)
group_cols <- c('Physiological/lifestyle'='#D6AFB9', 'Psychological'='#7EC6D3', 'Social/academic'='#ECB884')
W0 <- nets[[1]]$graph[features,features]
W1 <- nets[[2]]$graph[features,features]
L <- averageLayout(W0, W1)
png(file.path(fig, 'Figure3_binary_networks.png'), width=3300, height=1550, res=300)
par(mfrow=c(1,2), mar=c(2,2,3,2), family='sans')
qgraph(W1, layout=L, groups=groups, color=unname(group_cols), labels=labs, nodeNames=labs,
       posCol='#6095CE', negCol='#E87D72', fade=TRUE, vsize=6.8, label.cex=.68,
       legend=FALSE, title='a  SCREEN-positive', title.cex=1.7, details=FALSE)
qgraph(W0, layout=L, groups=groups, color=unname(group_cols), labels=labs, nodeNames=labs,
       posCol='#6095CE', negCol='#E87D72', fade=TRUE, vsize=6.8, label.cex=.68,
       legend=TRUE, legend.cex=.45, legend.mode='groups', title='b  SCREEN-negative',
       title.cex=1.7, details=FALSE)
dev.off()

# Figure 4: reference-style standardized strength and expected influence.
c0 <- read.csv(file.path(bin, 'centrality_group0.csv'), stringsAsFactors=FALSE)
c1 <- read.csv(file.path(bin, 'centrality_group1.csv'), stringsAsFactors=FALSE)
long <- rbind(
  data.frame(feature=c0$feature, group='SCREEN-negative', Strength=scale(c0$strength)[,1], ExpectedInfluence=scale(c0$expected_influence)[,1]),
  data.frame(feature=c1$feature, group='SCREEN-positive', Strength=scale(c1$strength)[,1], ExpectedInfluence=scale(c1$expected_influence)[,1])
)
long$abbr <- unname(abbr[long$feature])
ord <- c1$feature[order(c1$strength)]
long$abbr <- factor(long$abbr, levels=unname(abbr[ord]))
make_cent <- function(metric) {
  ggplot(long, aes(x=abbr, y=.data[[metric]], colour=group, group=group)) +
    geom_line(linewidth=.7) + geom_point(size=1.5) + coord_flip() +
    scale_colour_manual(values=c('SCREEN-positive'='#9BC0C5','SCREEN-negative'='#EEACC2')) +
    labs(x='Nodes', y=metric) + theme_bw(base_size=9) +
    theme(legend.position='bottom', legend.title=element_blank(), panel.grid.minor=element_blank())
}
png(file.path(fig, 'Figure4_centrality_contrast.png'), width=3000, height=1700, res=300)
grid.arrange(make_cent('Strength'), make_cent('ExpectedInfluence'), ncol=2)
dev.off()

# Figure 5: reference stacked contribution chart.
ewm <- ewm[order(ewm$composite, decreasing=TRUE), ]
ewm$abbr <- unname(abbr[ewm$feature])
write.csv(ewm, file.path(fig, 'TableS_entropy_weight_ranking.csv'), row.names=FALSE)
png(file.path(fig, 'Figure5_entropy_scores.png'), width=3000, height=1800, res=300)
par(mar=c(7,5,2,2), family='sans')
bars <- barplot(rbind(ewm$network_component, ewm$importance_component), names.arg=ewm$abbr,
                las=2, col=c('#81A9D4','#75CADD'), border=NA,
                ylab='Comprehensive entropy score', cex.names=.75)
text(bars, ewm$composite + .015, sprintf('%.3f', ewm$composite), cex=.55)
legend('topright', legend=c('Centrality','Importance'), fill=c('#81A9D4','#75CADD'), bty='n')
dev.off()

# Supplementary figures from the completed binary bootstrap objects.
b0n <- readRDS(file.path(bin, 'bootstrap_nonparametric_group0.rds'))
b1n <- readRDS(file.path(bin, 'bootstrap_nonparametric_group1.rds'))
b0c <- readRDS(file.path(bin, 'bootstrap_case_group0.rds'))
b1c <- readRDS(file.path(bin, 'bootstrap_case_group1.rds'))
png(file.path(fig, 'FigureS1_edge_accuracy.png'), width=3300, height=1700, res=300)
grid.arrange(plot(b1n, labels=FALSE, order='sample'), plot(b0n, labels=FALSE, order='sample'), ncol=2)
dev.off()
png(file.path(fig, 'FigureS2_case_dropping.png'), width=3300, height=1700, res=300)
grid.arrange(plot(b1c, c('strength','expectedInfluence')), plot(b0c, c('strength','expectedInfluence')), ncol=2)
dev.off()

cat('Final binary figures written to', fig, '\n')

suppressPackageStartupMessages({
  library(bootnet); library(qgraph); library(NetworkComparisonTest)
  library(networktools); library(psych); library(huge)
})

root <- dirname(dirname(dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value=TRUE)[1])))))
base <- file.path(root,'data','binary_cutoff41')
out <- file.path(root,'reruns','additional_checks')
dir.create(out,showWarnings=FALSE,recursive=TRUE)
seed <- 20260911
d <- read.csv(file.path(base,'analysis_data.csv'),check.names=FALSE)
vars <- setdiff(names(d),'SCREEN_cutoff41')

# 3: coefficient omega. Item scoring matches stored totals when reverse-keyed items are documented.
sav_path <- Sys.getenv('SCREEN41_SOURCE_SAV', unset='')
if (!nzchar(sav_path)) stop('Set SCREEN41_SOURCE_SAV to the source SAV file before running this optional audit.')
raw <- haven::read_sav(sav_path)
scales <- list(
  SCREEN=paste0('J',1:18), PHQ9=paste0('P',1:9), GAD7=paste0('G',1:7),
  MiniSPIN=paste0('S',1:3), ULS3=paste0('U',1:3), Flourishing=paste0('F',1:8),
  CDRISC=paste0('R',1:6), FFTS=paste0('SB',1:8), NSSI=paste0('N',1:12),
  HPPQ=paste0('FM',1:7), PeerVictimization=paste0('B',1:8), TASS=paste0('FW',1:5),
  SSS=paste0('M',1:6), MSPSS_Family=c('ZC3','ZC4','ZC8','ZC11'),
  MSPSS_Friends=c('ZC6','ZC7','ZC9','ZC12'), MSPSS_SignificantOther=c('ZC1','ZC2','ZC5','ZC10'))
rev <- list(CDRISC=c('R2','R6'),HPPQ=c('FM3','FM5'))
rel <- data.frame()
for(nm in names(scales)){
  x <- as.data.frame(raw[,scales[[nm]]])
  for(v in rev[[nm]]) if(!is.null(v)) x[[v]] <- max(x[[v]],na.rm=TRUE)+min(x[[v]],na.rm=TRUE)-x[[v]]
  a <- psych::alpha(x,warnings=FALSE,check.keys=FALSE)$total$raw_alpha
  om <- tryCatch(psych::omega(x,nfactors=1,plot=FALSE,warnings=FALSE,title=nm)$omega.tot,error=function(e) NA_real_)
  rel <- rbind(rel,data.frame(scale=nm,n_complete=sum(complete.cases(x)),alpha=a,omega_total=om))
}
write.csv(rel,file.path(out,'03_reliability_alpha_omega.csv'),row.names=FALSE)

version_row <- data.frame(
  R=R.version.string,qgraph=as.character(packageVersion('qgraph')),
  bootnet=as.character(packageVersion('bootnet')),
  NetworkComparisonTest=as.character(packageVersion('NetworkComparisonTest')),
  huge=as.character(packageVersion('huge')),psych=as.character(packageVersion('psych')),
  networktools=as.character(packageVersion('networktools')),seed=seed)
write.csv(version_row,file.path(out,'05_R_reproducibility.csv'),row.names=FALSE)

edge_count <- function(W) sum(W[upper.tri(W)]!=0)
cent <- function(W) data.frame(feature=colnames(W),strength=rowSums(abs(W)),expected_influence=rowSums(W))
estimate_spearman <- function(x) estimateNetwork(x,default='EBICglasso',tuning=.5,corMethod='cor',corArgs=list(method='spearman',use='pairwise.complete.obs'),verbose=FALSE)

# 13: equal-n resampling. Fixed positive network; negative resampled network and 100 NCT runs.
pos <- d[d$SCREEN_cutoff41==1 & complete.cases(d[vars]),vars,drop=FALSE]
neg <- d[d$SCREEN_cutoff41==0 & complete.cases(d[vars]),vars,drop=FALSE]
net_pos <- estimate_spearman(pos)
run_equal_n <- function(i){
  set.seed(seed + i)
  idx <- sample(seq_len(nrow(neg)),nrow(pos),replace=FALSE)
  net_neg <- estimate_spearman(neg[idx,,drop=FALSE])
  set.seed(seed + 1000 + i)
  nct <- NCT(net_pos,net_neg,it=1000,weighted=TRUE,test.edges=FALSE,test.centrality=FALSE,progressbar=FALSE)
  data.frame(replicate=i,p_structure=nct$nwinv.pval,p_strength=nct$glstrinv.pval,negative_global_strength=sum(abs(net_neg$graph[upper.tri(net_neg$graph)])))
}
equal_n <- do.call(rbind,parallel::mclapply(1:100,run_equal_n,mc.cores=10,mc.preschedule=TRUE,mc.set.seed=FALSE))
write.csv(equal_n,file.path(out,'13_equal_n_NCT_100_repeats.csv'),row.names=FALSE)
summary13 <- data.frame(
  test=c('structure','global_strength'),
  p_lt_05=c(sum(equal_n$p_structure<.05),sum(equal_n$p_strength<.05)),
  p_median=c(median(equal_n$p_structure),median(equal_n$p_strength)),
  p_q1=c(quantile(equal_n$p_structure,.25),quantile(equal_n$p_strength,.25)),
  p_q3=c(quantile(equal_n$p_structure,.75),quantile(equal_n$p_strength,.75)))
write.csv(summary13,file.path(out,'13_equal_n_NCT_summary.csv'),row.names=FALSE)
write.csv(data.frame(mean=mean(equal_n$negative_global_strength),sd=sd(equal_n$negative_global_strength),positive_reference=sum(abs(net_pos$graph[upper.tri(net_pos$graph)]))),file.path(out,'13_equal_n_strength_summary.csv'),row.names=FALSE)

# 14: nonparanormal transformation followed by the same EBICglasso estimator.
set.seed(seed)
pos_npn <- huge::huge.npn(as.matrix(pos),npn.func='shrinkage',verbose=FALSE)
neg_npn <- huge::huge.npn(as.matrix(neg),npn.func='shrinkage',verbose=FALSE)
colnames(pos_npn)<-vars;colnames(neg_npn)<-vars
net_pos_npn <- estimateNetwork(pos_npn,default='EBICglasso',tuning=.5,corMethod='cor',corArgs=list(method='pearson'),verbose=FALSE)
net_neg_npn <- estimateNetwork(neg_npn,default='EBICglasso',tuning=.5,corMethod='cor',corArgs=list(method='pearson'),verbose=FALSE)
set.seed(seed)
nct_npn <- NCT(net_pos_npn,net_neg_npn,it=1000,weighted=TRUE,test.edges=FALSE,test.centrality=FALSE,progressbar=FALSE)
write.csv(data.frame(method='huge.npn shrinkage + EBICglasso',positive_edges=edge_count(net_pos_npn$graph),negative_edges=edge_count(net_neg_npn$graph),p_structure=nct_npn$nwinv.pval,p_strength=nct_npn$glstrinv.pval),file.path(out,'14_npn_network_summary.csv'),row.names=FALSE)
write.csv(head(cent(net_pos_npn$graph)[order(-cent(net_pos_npn$graph)$strength),],8),file.path(out,'14_npn_positive_strength_top8.csv'),row.names=FALSE)

# 15: full-sample median imputation within predictor, followed by group-specific networks.
imp <- d
for(v in vars) imp[[v]][is.na(imp[[v]])] <- median(imp[[v]],na.rm=TRUE)
pos_i <- imp[imp$SCREEN_cutoff41==1,vars,drop=FALSE]; neg_i <- imp[imp$SCREEN_cutoff41==0,vars,drop=FALSE]
net_pos_i <- estimate_spearman(pos_i);net_neg_i <- estimate_spearman(neg_i)
set.seed(seed)
nct_i <- NCT(net_pos_i,net_neg_i,it=1000,weighted=TRUE,test.edges=FALSE,test.centrality=FALSE,progressbar=FALSE)
write.csv(data.frame(method='full-sample median imputation + Spearman EBICglasso',positive_n=nrow(pos_i),negative_n=nrow(neg_i),positive_edges=edge_count(net_pos_i$graph),negative_edges=edge_count(net_neg_i$graph),p_structure=nct_i$nwinv.pval,p_strength=nct_i$glstrinv.pval),file.path(out,'15_imputed_network_summary.csv'),row.names=FALSE)
write.csv(head(cent(net_pos_i$graph)[order(-cent(net_pos_i$graph)$strength),],8),file.path(out,'15_imputed_positive_strength_top8.csv'),row.names=FALSE)

cat('R analyses complete:',out,'\n')

suppressPackageStartupMessages({
  library(bootnet)
  library(ggplot2)
  library(gridExtra)
})

# ======================= Editable settings =======================
rerun_bootstrap <- FALSE  # FALSE: use saved RDS; TRUE: rerun from CSV
n_boots <- 1000
n_cores <- 2
seed_positive <- 20260913
seed_negative <- 20260912
width_in <- 11
height_in <- 5.67
dpi <- 300
base_size <- 11
strength_colour <- "#2878B5"
ei_colour <- "#D95F02"
# ================================================================

args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
script_dir <- if (length(file_arg)) {
  dirname(normalizePath(sub("^--file=", "", file_arg[1])))
} else getwd()

data_dir <- file.path(dirname(dirname(script_dir)), "data", "network_figures", "FigureS3_case_dropping")
output_dir <- file.path(dirname(dirname(script_dir)), "figure_exports")
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

pos_rds <- file.path(data_dir, "bootstrap_case_SCREEN_positive.rds")
neg_rds <- file.path(data_dir, "bootstrap_case_SCREEN_negative.rds")
pos_csv <- file.path(data_dir, "network_input_SCREEN_positive_n872.csv")
neg_csv <- file.path(data_dir, "network_input_SCREEN_negative_n1843.csv")

estimate_spearman <- function(x) {
  estimateNetwork(
    x, default = "EBICglasso", tuning = 0.5,
    corMethod = "cor",
    corArgs = list(method = "spearman", use = "pairwise.complete.obs"),
    verbose = FALSE
  )
}

if (rerun_bootstrap) {
  pos_data <- read.csv(pos_csv, check.names = FALSE)
  neg_data <- read.csv(neg_csv, check.names = FALSE)

  set.seed(seed_positive)
  pos_boot <- bootnet(
    estimate_spearman(pos_data), nBoots = n_boots, nCores = n_cores,
    type = "case", statistics = c("strength", "expectedInfluence"),
    verbose = FALSE
  )

  set.seed(seed_negative)
  neg_boot <- bootnet(
    estimate_spearman(neg_data), nBoots = n_boots, nCores = n_cores,
    type = "case", statistics = c("strength", "expectedInfluence"),
    verbose = FALSE
  )
  saveRDS(pos_boot, file.path(output_dir, basename(pos_rds)))
  saveRDS(neg_boot, file.path(output_dir, basename(neg_rds)))
} else {
  pos_boot <- readRDS(pos_rds)
  neg_boot <- readRDS(neg_rds)
}

make_panel <- function(x, title) {
  plot(x, statistics = c("strength", "expectedInfluence")) +
    labs(
      title = title,
      x = "Percentage of cases retained",
      y = "Correlation with original centrality"
    ) +
    scale_colour_manual(values = c(
      strength = strength_colour,
      expectedInfluence = ei_colour,
      Strength = strength_colour,
      "Expected Influence" = ei_colour
    )) +
    theme_bw(base_size = base_size) +
    theme(
      plot.title = element_text(face = "bold", hjust = 0),
      panel.grid.minor = element_blank(),
      legend.position = "bottom",
      legend.title = element_blank()
    )
}

p_pos <- make_panel(pos_boot, "a  SCREEN-positive")
p_neg <- make_panel(neg_boot, "b  SCREEN-negative")
combined <- arrangeGrob(p_pos, p_neg, ncol = 2)

ggsave(file.path(output_dir, "FigureS3_case_dropping.png"),
       combined, width = width_in, height = height_in, dpi = dpi, bg = "white")
ggsave(file.path(output_dir, "FigureS3_case_dropping.pdf"),
       combined, width = width_in, height = height_in, device = cairo_pdf)

print(corStability(pos_boot))
print(corStability(neg_boot))
message("Outputs written to: ", script_dir)

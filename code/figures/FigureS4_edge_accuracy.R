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

width_in <- 18
height_in <- 18
dpi <- 600
base_size <- 10
show_edge_labels <- FALSE
edge_order <- "sample"       # original analysis: "sample"
plot_bootstrap_mean <- TRUE
plot_sample_estimate <- TRUE
sample_colour <- "#B2182B"
bootstrap_mean_colour <- "#1A1A1A"
interval_colour <- "#707070"
interval_alpha <- 0.12
# ================================================================

args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
script_dir <- if (length(file_arg)) {
  dirname(normalizePath(sub("^--file=", "", file_arg[1])))
} else getwd()

data_dir <- file.path(dirname(dirname(script_dir)), "data", "network_figures", "FigureS4_edge_accuracy")
output_dir <- file.path(dirname(dirname(script_dir)), "figure_exports")
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

pos_rds <- file.path(data_dir, "bootstrap_nonparametric_SCREEN_positive.rds")
neg_rds <- file.path(data_dir, "bootstrap_nonparametric_SCREEN_negative.rds")
pos_csv <- file.path(data_dir, "network_input_SCREEN_positive_n872.csv")
neg_csv <- file.path(data_dir, "network_input_SCREEN_negative_n1843.csv")

estimate_spearman <- function(x) {
  estimateNetwork(
    x,
    default = "EBICglasso",
    tuning = 0.5,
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
    estimate_spearman(pos_data),
    nBoots = n_boots,
    nCores = n_cores,
    type = "nonparametric",
    statistics = c("edge", "strength", "expectedInfluence"),
    verbose = FALSE
  )

  set.seed(seed_negative)
  neg_boot <- bootnet(
    estimate_spearman(neg_data),
    nBoots = n_boots,
    nCores = n_cores,
    type = "nonparametric",
    statistics = c("edge", "strength", "expectedInfluence"),
    verbose = FALSE
  )

  saveRDS(pos_boot, file.path(output_dir, basename(pos_rds)))
  saveRDS(neg_boot, file.path(output_dir, basename(neg_rds)))
} else {
  pos_boot <- readRDS(pos_rds)
  neg_boot <- readRDS(neg_rds)
}

make_panel <- function(x, panel_title) {
  # bootnet's standard accuracy plot:
  # black points = sample estimates;
  # red points = bootstrap means;
  # horizontal bands/error bars = 95% bootstrap intervals.
  plot(
    x,
    labels = show_edge_labels,
    order = edge_order,
    sampleColor = sample_colour,
    meanColor = bootstrap_mean_colour,
    bootColor = interval_colour,
    areaAlpha = interval_alpha,
    alpha = 0.05
  ) +
    labs(
      title = panel_title,
      x = "Edge weight",
      y = NULL
    ) +
    theme_bw(base_size = base_size) +
    theme(
      plot.title = element_text(face = "bold", hjust = 0),
      panel.grid.minor = element_blank(),
      legend.position = "bottom",
      legend.title = element_blank(),
      axis.text.x = element_text(size = 6)
    )
}

p_positive <- make_panel(pos_boot, "a  SCREEN-positive")
p_negative <- make_panel(neg_boot, "b  SCREEN-negative")
combined <- arrangeGrob(p_positive, p_negative, nrow = 1)

ggsave(
  file.path(output_dir, "FigureS4_edge_accuracy.png"),
  combined, width = width_in, height = height_in, dpi = dpi, bg = "white"
)
ggsave(
  file.path(output_dir, "FigureS4_edge_accuracy.pdf"),
  combined, width = width_in, height = height_in, device = cairo_pdf
)

message("Outputs written to: ", script_dir)

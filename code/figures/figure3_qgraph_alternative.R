#!/usr/bin/env Rscript

# Figure 3: predictor networks by SCREEN status
#
# Edit only the PARAMETER BLOCK below for most visual changes. The two panels
# deliberately share the same node layout and edge-weight scale so that visual
# differences reflect the estimated networks rather than plotting defaults.

suppressPackageStartupMessages({
  library(qgraph)
})

# -----------------------------------------------------------------------------
# PARAMETER BLOCK: change these values to tune the appearance
# -----------------------------------------------------------------------------
PROJECT_ROOT <- Sys.getenv(
  'SCREEN41_PROJECT_ROOT',
  unset = dirname(dirname(dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value=TRUE)[1])))))
)
INPUT_DIR <- Sys.getenv('SCREEN41_DATA_DIR', unset=file.path(PROJECT_ROOT, 'data', 'binary_cutoff41'))
OUTPUT_DIR <- Sys.getenv('SCREEN41_OUTPUT_DIR', unset=file.path(PROJECT_ROOT, 'figure_exports', 'qgraph_alternative'))
OUTPUT_STEM <- file.path(OUTPUT_DIR, 'Figure3_predictor_networks_SCREEN_status')

# Canvas and export settings
FIG_WIDTH_IN <- 12.5
FIG_HEIGHT_IN <- 5.2
PNG_DPI <- 600
EXPORT_PNG <- TRUE
EXPORT_PDF <- TRUE
EXPORT_SVG <- TRUE

# Panel titles and panel spacing
TITLE_POSITIVE <- 'a. SCREEN-positive'
TITLE_NEGATIVE <- 'b. SCREEN-negative'
TITLE_CEX <- 1.5
PANEL_MAR <- c(1.2, 1.2, 2.8, 1.2)
PANEL_GAP <- 11.55

# Node appearance
NODE_SIZE <- 12
NODE_SIZE_SCALE <- 1.0
NODE_LABEL_CEX <- 1
NODE_LABEL_COLOR <- 'black'
NODE_BORDER_COLOR <- 'black'
NODE_BORDER_LWD <- 1.0
NODE_SHAPE <- 'circle'

# Edge appearance
POSITIVE_EDGE_COLOR <- '#6095CE'
NEGATIVE_EDGE_COLOR <- '#E87D72'
EDGE_FADE <- TRUE
EDGE_LWD <- 18
EDGE_OPACITY <- 0
EDGE_CUT <- 0.0
EDGE_THRESHOLD <- 0.0

# Domain colours. Names must match the domain labels in the abbreviation key.
DOMAIN_COLORS <- c(
  'Physiological/lifestyle' = '#D6AFB9',
  'Psychological' = '#7EC6D3',
  'Family/social' = '#EC4584',
  'School' = '#E4C28C'
)
LEGEND_ON <- FALSE
LEGEND_CEX <- 1.2
LEGEND_MODE <- 'groups'

# Layout. Set LAYOUT_SEED to make the layout reproducible.
LAYOUT_SEED <- 20260914
LAYOUT_ALGORITHM <- 'spring'

# -----------------------------------------------------------------------------
# Data and plotting helpers
# -----------------------------------------------------------------------------
dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

key_path <- file.path(INPUT_DIR, 'table_figure_abbreviation_key_25.csv')
network_path <- file.path(INPUT_DIR, 'network_objects.rds')
if (!file.exists(key_path)) stop('Missing abbreviation key: ', key_path)
if (!file.exists(network_path)) stop('Missing network object file: ', network_path)

key <- read.csv(key_path, stringsAsFactors = FALSE, check.names = FALSE)
nets <- readRDS(network_path)
if (length(nets) < 2) stop('network_objects.rds must contain both outcome groups.')

features <- key$feature
labels <- unname(setNames(key$abbreviation, key$feature)[features])
domains <- key$domain
if (anyNA(labels) || anyNA(domains)) stop('Every feature needs an abbreviation and domain.')

groups <- split(seq_along(features), domains)
group_colors <- unname(DOMAIN_COLORS[names(groups)])
if (anyNA(group_colors)) {
  stop('DOMAIN_COLORS is missing at least one domain: ',
       paste(setdiff(names(groups), names(DOMAIN_COLORS)), collapse = ', '))
}

W_negative <- nets[[1]]$graph[features, features, drop = FALSE]
W_positive <- nets[[2]]$graph[features, features, drop = FALSE]
if (!identical(rownames(W_negative), features) || !identical(colnames(W_negative), features)) {
  stop('Negative network does not contain the expected feature order.')
}
if (!identical(rownames(W_positive), features) || !identical(colnames(W_positive), features)) {
  stop('Positive network does not contain the expected feature order.')
}

# Shared layout and edge scale are intentional: do not calculate them separately.
set.seed(LAYOUT_SEED)
layout_shared <- averageLayout(W_positive, W_negative)
edge_max_shared <- max(abs(c(W_positive, W_negative)), na.rm = TRUE)

qgraph_panel <- function(W, title, show_legend = FALSE) {
  qgraph(
    input = W,
    layout = layout_shared,
    groups = groups,
    color = group_colors,
    labels = labels,
    nodeNames = labels,
    shape = NODE_SHAPE,
    vsize = NODE_SIZE * NODE_SIZE_SCALE,
    label.cex = NODE_LABEL_CEX,
    label.color = NODE_LABEL_COLOR,
    border.color = NODE_BORDER_COLOR,
    border.width = NODE_BORDER_LWD,
    posCol = POSITIVE_EDGE_COLOR,
    negCol = NEGATIVE_EDGE_COLOR,
    fade = EDGE_FADE,
    cut = EDGE_CUT,
    threshold = EDGE_THRESHOLD,
    maximum = edge_max_shared,
    esize = EDGE_LWD,
    edge.labels = FALSE,
    legend = show_legend,
    legend.cex = LEGEND_CEX,
    legend.mode = LEGEND_MODE,
    title = title,
    title.cex = TITLE_CEX,
    mar = PANEL_MAR,
    details = FALSE,
    normalize = TRUE,
    DoNotPlot = FALSE
  )
}

draw_figure <- function() {
  op <- par(no.readonly = TRUE)
  on.exit(par(op), add = TRUE)
  
  # Three columns: positive network, negative network, independent legend.
  # The first two columns have exactly the same width.
  layout(
    matrix(c(1, 2, 3), nrow = 1),
    widths = c(1, 1, 0.34)
  )
  
  par(
    mar = PANEL_MAR,
    xpd = FALSE,
    family = "Arial"
  )
  qgraph_panel(
    W_positive,
    TITLE_POSITIVE,
    show_legend = FALSE
  )
  
  par(
    mar = PANEL_MAR,
    xpd = FALSE,
    family = "Arial"
  )
  qgraph_panel(
    W_negative,
    TITLE_NEGATIVE,
    show_legend = FALSE
  )
  
  # Independent legend panel; it no longer changes either network width.
  par(
    mar = c(0, 0, 0, 0),
    xpd = TRUE,
    family = "Arial"
  )
  plot.new()
  
  legend(
    "center",
    legend = names(DOMAIN_COLORS),
    pch = 21,
    pt.bg = unname(DOMAIN_COLORS),
    col = NODE_BORDER_COLOR,
    pt.cex = 1.25,
    pt.lwd = NODE_BORDER_LWD,
    cex = LEGEND_CEX,
    bty = "n",
    y.intersp = 1.25,
    x.intersp = 0.7
  )
}
if (EXPORT_PNG) {
  png(
    filename = paste0(OUTPUT_STEM, '.png'),
    width = FIG_WIDTH_IN,
    height = FIG_HEIGHT_IN,
    units = 'in',
    res = PNG_DPI,
    type = 'cairo'
  )
  draw_figure()
  dev.off()
}

if (EXPORT_PDF) {
  grDevices::cairo_pdf(
    filename = paste0(OUTPUT_STEM, '.pdf'),
    width = FIG_WIDTH_IN,
    height = FIG_HEIGHT_IN,
    family = 'Arial'
  )
  draw_figure()
  dev.off()
}

if (EXPORT_SVG) {
  grDevices::svg(
    filename = paste0(OUTPUT_STEM, '.svg'),
    width = FIG_WIDTH_IN,
    height = FIG_HEIGHT_IN,
    onefile = TRUE,
    family = 'Arial'
  )
  draw_figure()
  dev.off()
}

write.csv(
  data.frame(
    feature = features,
    abbreviation = labels,
    domain = domains,
    layout_x = layout_shared[, 1],
    layout_y = layout_shared[, 2]
  ),
  file.path(OUTPUT_DIR, 'Figure3_shared_layout_coordinates.csv'),
  row.names = FALSE
)

cat('Figure 3 written to:', OUTPUT_STEM, '\n')
cat('Shared edge maximum:', sprintf('%.6f', edge_max_shared), '\n')

#!/usr/bin/env Rscript
# Requires curatedMetagenomicData 3.18.0 and its Bioconductor dependencies.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("Usage: Rscript scripts/download_cmd.R data/public_raw")
root <- args[[1]]
if (!requireNamespace("curatedMetagenomicData", quietly = TRUE)) {
  stop("Install curatedMetagenomicData 3.18.0 in R 4.5 / Bioconductor 3.22; see README.")
}
if (as.character(packageVersion("curatedMetagenomicData")) != "3.18.0") {
  stop("This public snapshot uses curatedMetagenomicData 3.18.0.")
}
suppressPackageStartupMessages({
  library(curatedMetagenomicData)
  library(SummarizedExperiment)
})
dir.create(root, recursive = TRUE, showWarnings = FALSE)
options(timeout = 100000)
cache <- file.path(normalizePath(root), "bioc_cache")
dir.create(cache, showWarnings = FALSE)
Sys.setenv(EXPERIMENT_HUB_CACHE = cache)
write_gz <- function(x, path, row_names = FALSE) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  con <- gzfile(path, "wt")
  on.exit(close(con))
  write.table(x, con, sep = "\t", quote = FALSE, row.names = row_names,
              col.names = if (row_names) NA else TRUE, na = "")
}
data("sampleMetadata", package = "curatedMetagenomicData")
meta <- as.data.frame(sampleMetadata)
duplicate <- duplicated(meta$sample_id) | duplicated(meta$sample_id, fromLast = TRUE)
meta$original_sample_id <- meta$sample_id
meta$sample_id[duplicate] <- paste(meta$sample_id[duplicate], meta$study_name[duplicate], sep = ".")
if (anyDuplicated(meta$sample_id)) stop("cMD metadata IDs are not unique")
write_gz(meta, file.path(root, "cMD/metadata/sample_metadata.tsv.gz"))
resources <- curatedMetagenomicData(".*relative_abundance", dryrun = FALSE, rownames = "short")
writeLines(names(resources), file.path(root, "cmd_resources.txt"))
merged <- mergeData(resources)
mat <- as.matrix(assay(merged))
tax <- as.data.frame(rowData(merged))
keep <- !is.na(tax$species) & tax$species != ""
species <- rowsum(mat[keep, , drop = FALSE], group = tax$species[keep], reorder = FALSE)
if (anyDuplicated(colnames(species))) stop("cMD abundance IDs are not unique")
if (!all(colnames(species) %in% meta$sample_id)) stop("cMD sample ID alignment failed")
write_gz(species, file.path(root, "cMD/abundance/species.tsv.gz"), TRUE)
tax$taxon <- rownames(mat)
write_gz(tax, file.path(root, "cMD/metadata/row_taxonomy.tsv.gz"))
capture.output(sessionInfo(), file = file.path(root, "cmd_sessionInfo.txt"))
message("cMD species profiles exported: ", ncol(species))

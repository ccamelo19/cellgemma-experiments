> Archived material from the original experiment series. See the [current results](../RESULTS.md) for the feedback study.

> Historical notes. See the [current roadmap](../../ROADMAP.md) for the latest status.

# Steps 01–03

## 01. v4 audit complete

Audited upstream 50177bc using the archived results and scripts/audit_interaction_inputs.py in the sibling cellgemma-review-50177bc snapshot. All three audit tests passed. The local checkout is older than this archive.

- Turn one gives the tumor IFNG in every arm. Treatment arms retain their assigned drug in subsequent prompts. On later turns the previous T-cell scores and tumor score gate IFNG and TNF. No drug and no cytokine causes a skipped tumor call.
- The tumor updates first. Its current scores and ligand changes determine the T-cell prompt in the same turn. Rules add IL2 and IFNG or TGFB1 and IL10, with IL2 as the fallback when no other signal was selected. The next tumor turn uses the resulting T-cell scores.
- The first turn adds the global mean vector before applying the decoded residual. Later turns add half the decoded residual to the current profile. Both clip at zero. Turns have no validated time unit.
- The archive contains 180 paired turns across 60 trajectories. T-cell IFNG input occurs in 99 turns and TGFB1 with IL10 input occurs in 33. These are input frequencies. There are 158 truncated T-cell outputs, 114 truncated tumor outputs and 13 skipped tumor calls. Seven turns have two nonempty outputs with neither flag set. Zero trajectories meet that test throughout.

## 02. Data verification blocked

Both GEO matrix URLs are recorded in benchmarks/manifest.tsv. Both downloads failed DNS resolution. File sizes, gzip integrity, checksums, matrix dimensions and sample-column mapping await successful retrieval. Replicate labels are GEO labels. Independence and pairing remain unverified.

## 03. Sample roles and leakage check

The [GSE264477 accession](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264477) lists 22 bulk samples. The manifest assigns six at 0 h to initialization and 16 at 6 or 12 h to scoring. The two CTL baselines are shared between WT and OVA. The sample sheet needs a verified matrix column-to-GSM mapping after download.

For [GSE103203](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE103203), epithelial co-culture and parallel control both provide day-21 outcomes. No eligible measured starting profiles are established. Keep this dataset out of the initial-state runner pending independent starting data.

Run benchmarks/split_profiles.py with the sample sheet and a JSON object keyed by GSM accession once the headers are verified. Give the runner access only to the initial output in its working directory. Keep the combined matrix and outcome file in the evaluator workspace. The splitter prepares separate files. Runtime isolation will be checked when the runner exists.

## Follow-up after the downloads arrived

Both files were read through the end of their gzip streams and hashed. The T-cell matrix has 35,976 unique gene IDs and 22 sample columns. The endometrial file has 29,384 differential-expression rows and a single C1/C2 contrast. It contains group values and no per-replicate day-zero profiles. The [GEO study](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE103203) describes endpoint samples and parallel controls. No matched starting profiles were located for either population. [GSE159266](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE159266) offers independent epithelial references from different specimens. These could support a sensitivity analysis with proxy inputs. They cannot supply the original starting state or the adipose stromal profile.

Run `python -B benchmarks/import_tcell.py MATRIX.gz NEW_OUTPUT_DIRECTORY`. The importer validates the header and nonnegative finite RPKM values, then writes six baseline columns and 16 outcome columns to separate tables. The mapping uses the GEO sample titles and matrix naming convention, anchored by GEO descriptions such as [GSM8218778](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8218778) and [GSM8218780](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8218780). Independent verification of all 22 GEO description fields and a runner isolation test remain open. Keep the endpoint table out of the runner workspace.

## Handoff for GSE168405

The processed counts are in `~/Downloads/GSE168405_assembloid_counts.csv.gz`. The gzip stream read successfully through all 20,697 data rows, with 5,829 cell columns. The matrix includes barcode prefixes such as P09D0 and P18D4dasa. The counts do not carry cell-type labels. The [GEO supplementary metadata](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE168nnn/GSE168405/suppl/GSE168405_assembloid_metadata.csv.gz) is needed next.

First inspect the metadata schema and verify a one-to-one join from matrix column ID to metadata, including the barcode suffix. Confirm sample, donor, condition and epithelial versus stromal labels and report counts per group. Exclude the dasatinib arm for the initial benchmark. Aggregate raw counts by biological sample and population, with normalization specified before scoring. Write day 0 and standard day 4 to separate files and keep the endpoint directory away from the simulator. Document that day 0 starts from an established co-culture and that the differentiation conditions change after it. Keep the original gzip files outside Git. No endpoint split or model run has been performed.

Metadata arrived and joined one-to-one to all 5,829 count columns. Treatment counts are {'Day0': 1975, 'Day4': 1793, 'Day4+dasatinib': 2061}. Three patient IDs are represented. Use the published cluster annotations to assign broad populations, then build sample-level pseudobulks and split day 0 from standard day 4. Hold out the dasatinib arm. Both source files are in Downloads.

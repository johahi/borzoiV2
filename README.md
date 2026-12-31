# BorzoiV2

Sequence-to-function models for the human genome and 12 other species datasets. From 524 kb of DNA they predict
genomic tracks at 32 bp resolution:
- **human** (GRCh38): 4,316 tracks of RNA-seq (including one merged track per GTEx tissue), DNase-seq, ATAC-seq and
  Fiber-seq accessibility;
- **mouse** (mm10): Borzoi's 828 mouse tracks;
- **cat, chimp, cow, dog, dogbasenji, goat, horse, macaque, mouse_ms, pig, rabbit, sheep**: mostly RNA-seq, each on
  its own genome assembly.

Use them to predict how a sequence variant changes gene expression or chromatin accessibility.

The architecture is Borzoi/Flashzoi-style: a convolutional tower, an 8-layer transformer and a U-net decoder, about
249 M parameters. This repository holds only the code to run the models. The weights are on the Hugging Face Hub:

| model | what it is |
|---|---|
| [`johahi/borzoiV2-distilled`](https://huggingface.co/johahi/borzoiV2-distilled) | one model distilled from 64 teachers (AlphaGenome recipe); start here |
| [`johahi/borzoiV2-teacher-replicate-0`](https://huggingface.co/johahi/borzoiV2-teacher-replicate-0) … `-3` | four teachers, identical except for the seed and trained for longer; average them for an ensemble |

All five share the architecture, the output heads and the track table, so they can be swapped freely.

## Install

```bash
pip install git+https://github.com/johahi/borzoiV2
pip install pyfaidx                                         # only for the genome example below
```

Requirements: Python ≥ 3.10, PyTorch ≥ 2.5, and an NVIDIA GPU with bf16 and flash-attention support (Ampere or
newer). Scoring a variant (batch 1, bf16) peaks at about 4 GB of GPU memory.

## Predict tracks

```python
import polars as pl
import torch
from borzoiv2 import BorzoiV2, one_hot

model = BorzoiV2.from_pretrained("johahi/borzoiV2-distilled").cuda()   # or a local directory
print(model.head_names)                         # ['human', 'mouse', 'cat', ...]
print(model.head_tracks("human"))               # one row per output track of that head

seq = "..."                                     # 524,288 bp of GRCh38 sequence (A/C/G/T/N)
x = one_hot(seq)[None].cuda()                   # [1, 4, 524288]
with torch.autocast("cuda", dtype=torch.bfloat16):
    y = model.predict(x)                        # human head: [1, 4316, 6144] coverage, forward + reverse complement
    y_mouse = model.predict(x_mm10, head="mouse")   # other heads read their own species' sequence
```

- The output covers the central 196,608 bp (6,144 bins of 32 bp). `full_window=True` returns all 16,352 bins
  (523,264 bp; only 16 bins are dropped at each edge). Predictions near the window edges see less context.
- `model(x, head=...)` returns a single forward pass on the model's internal ("squashed") scale. `model.predict(x)`
  averages the forward and reverse-complement passes and converts back to coverage. Pass `track_idx=` to compute
  only some tracks of the head.

## Score a variant's effect on a gene

```python
from pyfaidx import Fasta
from borzoiv2 import read_gtf_genes, variant_effect

fasta = Fasta("GRCh38.fa")
genes = read_gtf_genes("gencode.v46.annotation.gtf.gz", gene_ids=["ENSG00000188321"])   # ZNF559
gene = next(iter(genes.values()))
gtex = model.head_tracks("human").filter(pl.col("track_set") == "v2_gtex")   # one RNA track per GTEx tissue

# chr19:9324196 C>T, 1-based as in VCF; a GTEx eQTL of ZNF559 that lowers expression
lfc = variant_effect(model, fasta, "chr19", 9324196, "C", "T", gene, gtex["index"].to_list())
print(gtex.select("description").with_columns(lfc=pl.Series(lfc.numpy())))
```

The same as a command-line script:

```bash
python examples/score_variant.py --model johahi/borzoiV2-distilled --fasta GRCh38.fa \
    --gtf gencode.v46.annotation.gtf.gz --variant chr19:9324196:C:T --gene ENSG00000188321
```

This scoring rule produced our benchmark numbers:
1. The 524,288 bp window is centred on the variant.
2. A gene on the minus strand is scored on the reverse-complemented window, so the sense-strand RNA tracks always
   describe it.
3. Forward and reverse-complement predictions are averaged.
4. Predicted coverage is summed over every 32 bp bin that overlaps any exon of the gene (all transcripts merged).
5. The score is `log1p(alt) − log1p(ref)`.

For gene-level scores, use tracks with `strand` `+` or `.`. On the minus strand, the reverse-complemented
input already puts the gene on `+`. Other species work the same way: pass `head=`, that species' fasta and GTF.

## Output tracks

`tracks.tsv` ships with the weights and is loaded as `model.tracks`. It has one row per output of every head;
`model.head_tracks(head)` selects one head:

| column | meaning |
|---|---|
| `head`, `index` | output head, and row in that head's output |
| `identifier`, `description` | track name, and assay plus biosample (e.g. `RNA:GTEx_merged:Liver`) |
| `assay` | `RNA`, `DNASE`, `ATAC` or `FIBER` |
| `track_set` | human: `borzoi` (the original Borzoi targets) or one of the `v2_*` sets below; other species: `borzoi` (mouse head) or `ms_<group>` |
| `strand`, `strand_pair` | `+` / `-` for stranded RNA tracks, `.` for unstranded; the row of the opposite-strand partner (itself if unstranded) |
| `scale`, `clip_soft`, `track_transform`, `squash` | the transform the targets were trained on (see below) |
| `activation` | `softplus`, or `sigmoid` for the human Fiber-seq rows, whose targets are the fraction of accessible molecules |
| `genome` | the assembly the head's input sequence must come from |
| `source_file` | name of the source coverage file |

Human track sets:

| track_set | tracks | content |
|---|---:|---|
| `borzoi` | 2,449 | Borzoi's human DNase/ATAC (906) and RNA-seq (1,543) targets |
| `v2_rna_encode` | 613 | ENCODE RNA-seq, merged per biosample |
| `v2_gtex` | 54 | GTEx RNA-seq, merged per tissue |
| `v2_rna_catlas` | 32 | CATlas RNA |
| `v2_dnase` / `v2_dnase_borzoi` | 305 / 41 | DNase-seq, merged per biosample |
| `v2_atac` / `v2_atac_catlas` / `v2_atac_geo` / `v2_atac_atlas` | 167 / 570 / 15 / 49 | ATAC-seq: ENCODE, CATlas cell types, GEO, IGVF |
| `v2_fiber` | 21 | Fiber-seq percent accessible |

**Target transform.** Each target was `scale × softclip(f(coverage))`, where `softclip` compresses values above
`clip_soft`:
- `squash` = `borzoi`: f(x) = x^t;
- `squash` = `v2`: f(x) = (1 + x)^t − 1.

Here t is `track_transform`. `undo_squashed_scale` / `predict(unsquash=True)` invert it. By default every track is
inverted with the `borzoi` formula, which is what our published benchmark numbers used. `exact_inverse=True` inverts
each track with its own formula. The two differ only for RNA tracks with `squash` `v2`, mostly at low coverage.

## Training, in brief

- **Teachers:** one architecture, many random seeds, trained on every genomic fold. The data were human and mouse
  coverage tracks plus the other species' datasets, with low-mappability bases masked out of the loss. Each teacher
  was trained for 150k steps at batch 16. The four released teachers were then trained further to 300k steps: the
  learning rate re-warmed over 10k steps and decayed on a cosine.
- **Distilled model:** the same architecture, trained for 300k steps at batch 64. Each GPU held a different one of 64
  teachers at 150k steps. As in AlphaGenome, every training input carried random substitutions plus small
  insertions, deletions and inversions. The learning rate was constant at 2e-4 to 200k steps, then decayed on a
  cosine to 2e-6.
- **Architecture:**
  - stem: 15 bp convolution;
  - tower: five convolutional stages (768 → 1,536 channels), each followed by a residual block;
  - every norm is a GroupNorm, and every convolution is weight-standardized;
  - transformer: 8 blocks over 4,096 tokens of 128 bp with rotary position embeddings, where blocks 5–8 use
    differential attention;
  - decoder: a U-net back to 32 bp, then a shared 1,920-channel layer and one output conv per head.

## Caveats

- **No held-out regions.** All models were trained on every genomic fold, so they have seen every region of the
  genomes they were trained on. Benchmarks on these genomes measure seen-region performance. They cannot be compared
  like-for-like with models that hold out chromosomes.
- **Precision.** The models were trained and evaluated under bf16 autocast on GPU, which is the tested path. Distal
  variant effects are often around 0.1–1% of a gene's expression, close to bf16 rounding error. For small distal
  effects, fp16 with batch size 1 is more precise. Other precisions and CPU use PyTorch's default attention kernels
  and are untested.
- There is no cell-type input: each biosample is a separate output track.
- **Untrained human head rows in the initial HF release.** In `borzoiV2-distilled` and `borzoiV2-teacher-replicate-0`, all 2,449 legacy `track_set == "borzoi"` human rows (`0..2448`) and 42 of 43 `v2_atac_catlas` `humanbrain/subclass:*` rows (`4017..4059`, all except `OPC`) remain at untrained Kaiming-uniform initialization. Use `model.head_tracks("human", trained_only=True)` (1,825 rows) when selecting human tracks by assay or biosample.

## Citation and acknowledgements

The architecture builds on Borzoi (Linder et al., *Nature Genetics* 2025) and its PyTorch port and Flashzoi
(Hingerl, Karollus & Gagneur, bioRxiv 2024.12.18.629121). It also uses differential attention (Ye et al. 2024) and
BiT-style GroupNorm with weight standardization. The distillation recipe follows AlphaGenome (Avsec et al. 2025).
A citation for these models will be added.

Code: MIT license (see `LICENSE`).

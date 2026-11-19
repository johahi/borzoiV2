"""Predicted effect of one SNV on one gene, per GTEx tissue track.

    python examples/score_variant.py --model johahi/borzoiV2-distilled --fasta GRCh38.fa \
        --gtf gencode.v46.annotation.gtf.gz --variant chr19:9324196:C:T --gene ENSG00000188321

`--variant` is chrom:pos:ref:alt with a 1-based position (as in VCF). Prints log fold changes
(log1p alt - log1p ref of the gene's summed exonic RNA coverage), largest first.
"""

import argparse

import polars as pl
import torch
from pyfaidx import Fasta

from borzoiv2 import BorzoiV2, read_gtf_genes, variant_effect


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face repo id or local directory")
    ap.add_argument("--fasta", required=True, help="GRCh38 fasta (with .fai index)")
    ap.add_argument("--gtf", required=True, help="GENCODE GTF (exons are read from it)")
    ap.add_argument("--variant", required=True, help="chrom:pos:ref:alt, 1-based pos")
    ap.add_argument("--gene", required=True, help="Ensembl gene id (version optional)")
    ap.add_argument("--track_set", default="v2_gtex", help="track_set to score (default: GTEx tissues)")
    args = ap.parse_args()

    chrom, pos, ref, alt = args.variant.split(":")
    genes = read_gtf_genes(args.gtf, gene_ids=[args.gene])
    if not genes:
        raise SystemExit(f"{args.gene} not found in {args.gtf}")
    gene = next(iter(genes.values()))

    model = BorzoiV2.from_pretrained(args.model).cuda()
    tracks = model.head_tracks("human").filter((pl.col("track_set") == args.track_set) & (pl.col("strand") != "-"))
    lfc = variant_effect(model, Fasta(args.fasta), chrom, int(pos), ref, alt, gene, tracks["index"].to_list())

    out = tracks.select("index", "description").with_columns(lfc=pl.Series(lfc.numpy()))
    print(f"{args.variant} -> {gene.gene_id} ({gene.chrom}:{gene.tss + 1}, strand {gene.strand}), "
          f"distance to TSS {int(pos) - 1 - gene.tss:+,} bp")
    with pl.Config(tbl_rows=-1, fmt_str_lengths=60):
        print(out.sort(pl.col("lfc").abs(), descending=True))
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()

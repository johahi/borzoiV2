"""Sequence, gene and variant helpers.

These reproduce the rules our eQTL benchmark numbers were computed with:
- the 524,288 bp input window is centred on the variant;
- a gene's readout is the predicted RNA coverage summed over every 32 bp output bin that overlaps
  any of its exons (all transcripts merged), over the full 16352-bin output window;
- genes on the minus strand are scored on the reverse-complemented window, so the sense-strand
  RNA tracks always describe the gene;
- forward and reverse-complement passes are averaged, the coverage is summed, and the score is
  log1p(alt) - log1p(ref).
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass, field

import numpy as np
import torch

# A/C/G/T (either case) -> one-hot; N -> zeros; '.' marks positions beyond the chromosome end and
# is encoded as 0.25 each, as in training.
_LUT = np.zeros((256, 4), dtype=np.float32)
for _i, _b in enumerate("ACGT"):
    _LUT[ord(_b), _i] = 1.0
    _LUT[ord(_b.lower()), _i] = 1.0
_LUT[ord(".")] = 0.25


def one_hot(seq: str) -> torch.Tensor:
    """DNA string -> float32 tensor [4, len(seq)] (A, C, G, T)."""
    codes = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    return torch.from_numpy(_LUT[codes].T.copy())


def reverse_complement(x: torch.Tensor) -> torch.Tensor:
    """One-hot [..., 4, L] -> its reverse complement."""
    return x.flip(dims=(-2, -1))


def fetch(fasta, chrom: str, start: int, end: int) -> str:
    """Sequence [start, end) (0-based) from a pyfaidx.Fasta-like object; '.' beyond the chromosome."""
    record = fasta[chrom]
    n = len(record)
    left, right = max(0, -start), max(0, end - n)
    core = str(record[max(start, 0):min(end, n)]) if min(end, n) > max(start, 0) else ""
    return "." * left + core + "." * right


@dataclass
class Gene:
    gene_id: str
    chrom: str
    strand: str
    exons: list = field(default_factory=list)   # 0-based half-open (start, end), merged, sorted

    @property
    def tss(self) -> int:
        """0-based TSS of the gene's exon span."""
        return self.exons[0][0] if self.strand == "+" else self.exons[-1][1] - 1


def _merge(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [tuple(x) for x in out]


def read_gtf_genes(path: str, gene_ids=None, key: str = "gene_id") -> dict[str, Gene]:
    """Exons per gene from a GTF (e.g. GENCODE); all transcripts merged.

    `gene_ids` restricts the parse (versioned or unversioned Ensembl IDs both match).
    `key` is the attribute used as the dict key ('gene_id' or 'gene_name').
    """
    wanted = None if gene_ids is None else {g.split(".")[0] for g in gene_ids}
    exons, meta = {}, {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            a = line.rstrip("\n").split("\t")
            if len(a) < 9 or a[2] != "exon":
                continue
            attrs = dict(kv.strip().split(" ", 1) for kv in a[8].split(";") if kv.strip())
            gid = attrs["gene_id"].strip('"')
            if wanted is not None and gid.split(".")[0] not in wanted:
                continue
            name = attrs[key].strip('"')
            exons.setdefault(name, []).append((int(a[3]) - 1, int(a[4])))
            meta[name] = (a[0], a[6])
    return {g: Gene(g, *meta[g], _merge(iv)) for g, iv in exons.items()}


def exon_bins(gene: Gene, window_start: int, n_bins: int = 16_352, offset: int = 512,
              bin_size: int = 32) -> np.ndarray:
    """Output bins (forward-strand indices into the full-window output) touched by any exon.

    Output bin 0 starts at `window_start + offset` (the model drops 16 bins of 32 bp per side).
    """
    out_start = window_start + offset
    bins = []
    for s, e in gene.exons:
        lo = int(np.floor(max(0, s - out_start) / bin_size))
        hi = int(np.ceil(max(0, e - out_start) / bin_size))
        lo, hi = min(max(lo, 0), n_bins), min(max(hi, 0), n_bins)
        bins.extend(range(lo, hi))
    return np.unique(np.asarray(bins, dtype=np.int64))


@torch.no_grad()
def gene_log_counts(model, x: torch.Tensor, bins: np.ndarray, track_idx, head: str = "human",
                    exact_inverse: bool = False) -> torch.Tensor:
    """log1p(sum over `bins` of RC-averaged predicted coverage), per track. x: one-hot [1, 4, L]."""
    y = model.predict(x, head=head, full_window=True, track_idx=track_idx, rc_average=True, unsquash=True,
                      exact_inverse=exact_inverse)
    return torch.log1p(y[0][:, torch.as_tensor(bins, device=y.device)].sum(dim=-1))


@torch.no_grad()
def variant_effect(model, fasta, chrom: str, pos: int, ref: str, alt: str, gene: Gene, track_idx,
                   head: str = "human", device="cuda", dtype=torch.bfloat16, exact_inverse: bool = False) -> torch.Tensor:
    """Predicted log fold change of `gene` (alt vs ref) for one SNV, per track in `track_idx` of `head`.

    `pos` is the 1-based VCF position. The window is centred on the variant; ref and alt are run
    one at a time (batch 1) under autocast in `dtype`. `fasta` must be the head's genome assembly.
    `exact_inverse` see `BorzoiV2.undo_squashed_scale` (False reproduces our benchmark numbers).
    """
    if len(ref) != len(alt):
        raise ValueError("only substitutions (len(ref) == len(alt)) are supported")
    L = model.config.seq_len
    centre = pos - 1
    window_start = centre - L // 2
    seq = fetch(fasta, chrom, window_start, window_start + L)
    i = L // 2
    if seq[i:i + len(ref)].upper() != ref.upper():
        raise ValueError(f"reference mismatch at {chrom}:{pos}: genome has {seq[i:i + len(ref)]!r}, expected {ref!r}")
    ref_x = one_hot(seq)
    alt_x = one_hot(seq[:i] + alt + seq[i + len(alt):])
    bins = exon_bins(gene, window_start, n_bins=model.config.full_bins,
                     offset=(L - model.config.full_bins * model.config.bin_size) // 2,
                     bin_size=model.config.bin_size)
    if bins.size == 0:
        raise ValueError(f"{gene.gene_id} has no exon inside the output window")
    if gene.strand == "-":
        ref_x, alt_x = reverse_complement(ref_x), reverse_complement(alt_x)
        bins = (model.config.full_bins - 1) - bins
    with torch.autocast(torch.device(device).type, dtype=dtype):
        r = gene_log_counts(model, ref_x[None].to(device), bins, track_idx, head, exact_inverse)
        a = gene_log_counts(model, alt_x[None].to(device), bins, track_idx, head, exact_inverse)
    return (a - r).float().cpu()

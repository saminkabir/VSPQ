"""Sweep IndexVSPQ settings and write one CSV row per measurement.

python sweep_vspq.py --dataset sift --bytes 16 32 --out sift.csv
"""
import argparse
import csv
import statistics
import time

import faiss
import numpy as np

from data_loader import budget_to_bytes, load_for_faiss

ap = argparse.ArgumentParser(allow_abbrev=False)
ap.add_argument("--dataset", required=True, help="folder name, e.g. sift")
budget = ap.add_mutually_exclusive_group()
budget.add_argument("--bytes", type=int, nargs="+", default=[32])
budget.add_argument("--bits_per_dim", type=float, nargs="+",
                    help="sets the bytes per vector to bits_per_dim * d / 8")
ap.add_argument("--exp", nargs="+",
                default=["baseline", "interval", "kfactor"],
                help="baseline opq interval kfactor nbits partition split dcoarse")
ap.add_argument("--nt", type=int, default=65536)
ap.add_argument("--nq", type=int, default=None, help="default: all")
ap.add_argument("--nrun", type=int, default=5)
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="vspq.csv")
args = ap.parse_args()


xb, xq, gt = load_for_faiss(args.dataset, args.nq)
d, k = xb.shape[1], gt.shape[1]
if args.bits_per_dim is not None:
    args.bytes = [budget_to_bytes(b, d) for b in args.bits_per_dim]
rs = np.random.RandomState(args.seed)
xt = xb[rs.choice(len(xb), min(len(xb), args.nt), replace=False)]
SP = faiss.SearchParametersVSPQ
stats = faiss.cvar.indexVSPQ_stats
all_threads = faiss.omp_get_max_threads()
rows = []


def one_stage(M, nbits=8, partition="optimal"):
    index = faiss.IndexVSPQ(d, M, nbits)
    index.vspq.partition_type = getattr(index.vspq, "Partition_" + partition)
    return index


def two_stage(M, coarse_M=0, d_coarse=0):
    return faiss.IndexVSPQ(d, M, 8, faiss.METRIC_L2, True, coarse_M, d_coarse)


def measure(exp, method, nbytes, index, settings):
    """train and fill the index once, then time each search setting"""
    if hasattr(index, "vspq"):
        index.vspq.cp.seed = 1234 + args.seed
    t0 = time.perf_counter()
    index.train(xt)
    t1 = time.perf_counter()
    index.add(xb)
    t2 = time.perf_counter()
    assert index.sa_code_size() == nbytes, "not the same memory"
    for setting, params in settings:
        faiss.omp_set_num_threads(args.threads)
        index.search(xq, k, params=params)  # warm up
        times = []
        for _ in range(args.nrun):
            stats.reset()
            t = time.perf_counter()
            _, I = index.search(xq, k, params=params)
            times.append((time.perf_counter() - t) * 1000 / len(xq))
        faiss.omp_set_num_threads(all_threads)
        ms = statistics.median(times)
        scanned = stats.ncode * index.vspq.M if stats.nlookup else 0
        rows.append({
            "exp": exp, "method": method, "setting": setting,
            "bytes": nbytes, "k": k, "seed": args.seed,
            "recall": round(faiss.eval_intersection(I, gt) / gt.size, 4),
            "ms": round(ms, 4), "ms_min": round(min(times), 4),
            "ms_max": round(max(times), 4), "qps": round(1000 / ms, 1),
            "tables_read": round(stats.nlookup / scanned, 4) if scanned else "",
            "reranked": stats.nrerank // len(xq) or "",
            "train_s": round(t1 - t0, 1), "add_s": round(t2 - t1, 1),
        })
        print(rows[-1], flush=True)
    with open(args.out, "w", newline="") as f:  # save as we go
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


DEFAULT = [("default", None)]
K_FACTORS = [(f"k_factor={f}", SP(k_factor=f)) for f in (2, 5, 10, 20, 50)]

for B in args.bytes:
    if "baseline" in args.exp:
        for key, div in ((f"PQ{B}np", B), (f"PQ{2 * B}x4fs", 2 * B)):
            if d % div == 0:
                measure("baseline", key, B, faiss.index_factory(d, key),
                        DEFAULT)
    if "opq" in args.exp and d % B == 0:  # slow to train
        key = f"OPQ{B},PQ{B}np"
        measure("opq", key, B, faiss.index_factory(d, key), DEFAULT)
    if "interval" in args.exp:
        settings = [("full scan", SP(early_stop=False))]
        settings += [(f"check_interval={h}", SP(check_interval=h))
                     for h in (2, 4, 8, 16) if h < B]
        measure("interval", "one stage", B, one_stage(B), settings)
    if "kfactor" in args.exp:
        measure("kfactor", "two stages", B, two_stage(B), K_FACTORS)
    if "nbits" in args.exp:
        for nbits in (4, 8):
            M = 8 * B // nbits  # number of subspaces
            if M <= d:
                measure("nbits", f"one stage, {nbits} bits", B,
                        one_stage(M, nbits), DEFAULT)
    if "partition" in args.exp:
        for p in ("uniform", "optimal"):
            measure("partition", f"one stage, {p}", B,
                    one_stage(B, partition=p), DEFAULT)
    if "split" in args.exp:
        for frac in (0.4, 0.5, 0.64, 0.8):
            cM = 2 * round(frac * B)
            if cM <= d:
                measure("split", f"two stages, coarse_M={cM}", B,
                        two_stage(B, cM), K_FACTORS)
    if "dcoarse" in args.exp:
        cM = two_stage(B).get_coarse_M()
        for dc in range(cM, d + 1, cM):
            measure("dcoarse", f"two stages, d_coarse={dc}", B,
                    two_stage(B, cM, dc), K_FACTORS)

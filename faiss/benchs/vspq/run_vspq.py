"""Run one VSPQ setting on one dataset.

python run_vspq.py --dataset sift --bytes 32 --two_stage --k_factor 20
python run_vspq.py --dataset sift --bits_per_dim 2 --two_stage
"""
import argparse
import time

import faiss
import numpy as np

from data_loader import budget_to_bytes, load_for_faiss

# no abbreviations: --k would be read as --k_factor
ap = argparse.ArgumentParser(allow_abbrev=False)
ap.add_argument("--dataset", required=True, help="folder name, e.g. sift")
budget = ap.add_mutually_exclusive_group()
budget.add_argument("--bytes", type=int, default=32, help="bytes per vector")
budget.add_argument("--bits_per_dim", type=float,
                    help="sets the bytes per vector to bits_per_dim * d / 8")
ap.add_argument("--two_stage", action="store_true")
ap.add_argument("--coarse_M", type=int, default=0, help="0 = automatic")
ap.add_argument("--d_coarse", type=int, default=0, help="0 = automatic")
ap.add_argument("--k_factor", type=float, nargs="+", default=[10],
                help="two stages: one or more values")
ap.add_argument("--check_interval", type=int, nargs="+", default=[8],
                help="one stage: one or more values")
ap.add_argument("--nq", type=int, default=None, help="default: all queries")
ap.add_argument("--nt", type=int, default=65536, help="training vectors")
ap.add_argument("--threads", type=int, default=1, help="search threads")
ap.add_argument("--nrun", type=int, default=5)
ap.add_argument("--save", help="write the index to this file")
args = ap.parse_args()

faiss.omp_set_num_threads(args.threads)

xb, xq, gt = load_for_faiss(args.dataset, args.nq)
d, k = xb.shape[1], gt.shape[1]
if args.bits_per_dim is not None:
    args.bytes = budget_to_bytes(args.bits_per_dim, d)

index = faiss.IndexVSPQ(d, args.bytes, 8, faiss.METRIC_L2, args.two_stage,
                        args.coarse_M, args.d_coarse)
rs = np.random.RandomState(0)
sample = rs.choice(len(xb), min(len(xb), args.nt), replace=False)
t0 = time.perf_counter()
index.train(xb[sample])
t1 = time.perf_counter()
index.add(xb)
print(f"train {t1 - t0:.1f} s, add {time.perf_counter() - t1:.1f} s")
if args.two_stage:
    print(f"first stage: {index.coarse.code_size} bytes on {index.coarse.d} "
          f"components, second stage: {index.code_size} bytes")
if args.save:
    faiss.write_index(index, args.save)

SP = faiss.SearchParametersVSPQ
if args.two_stage:
    settings = [(f"k_factor={f:g}", SP(k_factor=f)) for f in args.k_factor]
else:
    settings = [(f"check_interval={h}", SP(check_interval=h))
                for h in args.check_interval]

faiss.omp_set_num_threads(args.threads)
for name, params in settings:
    index.search(xq, k, params=params)  # warm up
    times = []
    for _ in range(args.nrun):
        t = time.perf_counter()
        _, I = index.search(xq, k, params=params)
        times.append(time.perf_counter() - t)
    recall = faiss.eval_intersection(I, gt) / gt.size
    qps = len(xq) / np.median(times)
    print(f"{name:20s} recall@{k} {recall:.4f}  QPS {qps:.0f}")

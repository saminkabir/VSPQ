# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Compare the one-stage and two-stage variants of IndexVSPQ with PQ, OPQ and
fast-scan PQ at the same code size.

    python bench_vspq.py                                  # synthetic data
    python bench_vspq.py --xb base.npy --xq query.npy     # .npy or .fvecs
"""

import argparse
import time

import faiss
import numpy as np
from faiss.contrib.vecs_io import fvecs_read


def load(fname):
    x = fvecs_read(fname) if fname.endswith(".fvecs") else np.load(fname)
    return np.ascontiguousarray(x, dtype="float32")


def synthetic(d, nb, nq, decay):
    """rotated Gaussian, the i-th component has variance i^-decay"""
    rs = np.random.RandomState(123)
    x = rs.randn(nb + nq, d).astype("float32")
    x *= np.arange(1, d + 1, dtype="float32") ** (-decay / 2)
    rot, _ = np.linalg.qr(rs.randn(d, d))
    x = x @ rot.astype("float32")
    return x[:nb], x[nb:]


parser = argparse.ArgumentParser()
parser.add_argument("--xb", help="database vectors, also used for training")
parser.add_argument("--xq", help="query vectors")
parser.add_argument("--d", type=int, default=128)
parser.add_argument("--nb", type=int, default=1_000_000)
parser.add_argument("--nq", type=int, default=1000)
parser.add_argument("--decay", type=float, default=1.0)
parser.add_argument("--nt", type=int, default=65536)
parser.add_argument("--M", type=int, default=32, help="bytes per vector")
parser.add_argument("--k", type=int, default=10)
parser.add_argument(
    "--variants",
    nargs="+",
    default=["pq", "opq", "pqfs", "one_stage", "two_stage"],
    help="methods to run",
)
parser.add_argument(
    "--coarse_M", type=int, default=0, help="two stages, 0 = automatic"
)
parser.add_argument(
    "--d_coarse", type=int, default=0, help="two stages, 0 = automatic"
)
parser.add_argument("--threads", type=int, default=1, help="for the search")
parser.add_argument("--nrun", type=int, default=3)
parser.add_argument(
    "--scalar_gather",
    action="store_true",
    help="x86 only: avoid gather instructions in the PQ kernels, "
    "faster on CPUs where they are slow",
)
args = parser.parse_args()
faiss.cvar.SIMDConfig_scalar_gather = args.scalar_gather

if args.xb:
    xb, xq = load(args.xb), load(args.xq)[: args.nq]
else:
    xb, xq = synthetic(args.d, args.nb, args.nq, args.decay)
nb, d = xb.shape
rs = np.random.RandomState(0)
xt = xb[rs.choice(nb, min(nb, args.nt), replace=False)]
print(f"{nb=} nq={len(xq)} {d=} nt={len(xt)} M={args.M} k={args.k}")

_, gt = faiss.knn(xq, xb, args.k)
stats = faiss.cvar.indexVSPQ_stats
all_threads = faiss.omp_get_max_threads()


def run(name, index, params=None):
    faiss.omp_set_num_threads(args.threads)
    times = []
    for _ in range(args.nrun):
        stats.reset()
        t0 = time.time()
        _, I = index.search(xq, args.k, params=params)
        times.append(time.time() - t0)
    faiss.omp_set_num_threads(all_threads)
    recall = faiss.eval_intersection(I, gt) / gt.size
    ms = 1000 * min(times) / len(xq)
    extra = ""
    if stats.nrerank:
        extra = f"re-ranked {stats.nrerank // len(xq)}"
    elif stats.ncode:
        extra = f"tables read {stats.nlookup / stats.ncode / args.M:6.1%}"
    print(
        f"{name:33s} recall@{args.k} {recall:.4f}  {ms:8.3f} ms/query  "
        f"{1000 / ms:7.0f} QPS  {extra}",
        flush=True,
    )


def build(index):
    t0 = time.time()
    index.train(xt)
    t1 = time.time()
    index.add(xb)
    print(f"  train {t1 - t0:.1f} s, add {time.time() - t1:.1f} s")
    return index


M = args.M
for variant, key, divisor in (
    ("pq", f"PQ{M}np", M),
    ("opq", f"OPQ{M},PQ{M}np", M),
    ("pqfs", f"PQ{2 * M}x4fs", 2 * M),
):
    if variant not in args.variants:
        continue
    if d % divisor == 0:
        run(key, build(faiss.index_factory(d, key)))
    else:
        print(f"{key} skipped: {d=} is not a multiple of {divisor}")

if "one_stage" in args.variants:
    index = build(faiss.IndexVSPQ(d, M))
    dims = faiss.vector_to_array(index.vspq.subspace_dims)
    print(f"  {index.vspq.d_retained} of {d} components, widths {dims.tolist()}")
    # Same scan loop as with early stopping, but all the tables are read. This
    # is the baseline to measure the gain of early stopping: "full scan" uses
    # the PQ kernels, whose speed depends on the CPU (see --scalar_gather).
    params = faiss.SearchParametersVSPQ(early_stop=False)
    run("VSPQ, full scan", index, params)
    params = faiss.SearchParametersVSPQ(check_interval=M)
    run("VSPQ, same loop, no stopping", index, params)
    for h in 4, 8, 16:
        if h < M:
            params = faiss.SearchParametersVSPQ(check_interval=h)
            run(f"VSPQ, early stop, interval {h}", index, params)

if "two_stage" in args.variants:
    index = build(
        faiss.IndexVSPQ(
            d, M, 8, faiss.METRIC_L2, True, args.coarse_M, args.d_coarse
        )
    )
    print(
        f"  first stage {index.coarse.code_size} bytes on {index.coarse.d} "
        f"components, second stage {index.code_size} bytes"
    )
    for k_factor in 2, 5, 10, 20, 50:
        params = faiss.SearchParametersVSPQ(k_factor=k_factor)
        run(f"VSPQ two stages, k_factor {k_factor}", index, params)

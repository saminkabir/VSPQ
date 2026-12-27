"""python plot_vspq.py out.csv plot.png"""
import csv
import sys
from collections import defaultdict

import matplotlib.pyplot as plt

curves = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    curves[r["method"], r["bytes"]].append((float(r["recall"]), float(r["qps"])))
for (method, nbytes), points in curves.items():
    x, y = zip(*sorted(points))
    plt.plot(x, y, "o-", label=f"{method}, {nbytes} B")
plt.yscale("log")
plt.xlabel("recall")
plt.ylabel("queries per second")
plt.grid(alpha=0.3)
plt.legend(fontsize=7)
plt.savefig(sys.argv[2], dpi=150, bbox_inches="tight")

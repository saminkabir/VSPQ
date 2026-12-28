"""Load base vectors, queries and ground truth of a dataset."""
import faiss
import numpy as np

try:
    import pysvs as ps
except ImportError:  # newer releases are called svs
    import svs as ps

dataset_path = '/data/kabir/similarity-search/dataset/'


def read_vecs(filePath):
    return ps.read_vecs(dataset_path + filePath)


def get_data_generic(dataset):
    # data we will search through
    xb = read_vecs(dataset + '/base.fvecs')
    # query vectors
    xq = read_vecs(dataset + '/query.fvecs')
    # ids of the true nearest neighbors, nearest first
    gt = read_vecs(dataset + '/groundtruth.ivecs')
    return xb, xq, gt


def budget_to_bytes(bits_per_dim, d):
    """Bytes per vector for a budget in bits per dimension, rounded down"""
    nbytes = int(bits_per_dim * d / 8 + 1e-9)
    if not 1 <= nbytes <= d:
        raise ValueError(f"{bits_per_dim:g} bits per dimension x {d} dimensions "
                         f"= {nbytes} bytes, should be between 1 and {d}")
    print(f"budget: {bits_per_dim:g} bits per dimension x {d} dimensions "
          f"= {nbytes} bytes per vector")
    return nbytes


def load_for_faiss(dataset, nq=None):
    """Data in the types that Faiss needs.

    The number of neighbors k is the number of columns of the ground truth.
    """
    xb, xq, gt = get_data_generic(dataset)
    if xb.shape[1] != xq.shape[1] or len(xq) != len(gt):
        raise ValueError(f"sizes do not match: {xb.shape=} {xq.shape=} {gt.shape=}")
    k = gt.shape[1]
    xq, gt = xq[:nq], gt[:nq]
    xb = np.ascontiguousarray(xb, dtype='float32')
    xq = np.ascontiguousarray(xq, dtype='float32')
    gt = np.ascontiguousarray(gt, dtype='int64')

    # # check a few queries: VSPQ is run with L2 distances on these vectors
    # n = min(20, len(xq))
    # _, exact = faiss.knn(xq[:n], xb, k)
    # agree = faiss.eval_intersection(exact, gt[:n]) / (n * k)
    # if agree < 0.95:
    #     print(f"WARNING: the ground truth agrees with exact L2 search for only "
    #           f"{agree:.0%} of neighbors. Is it for another metric, or for "
    #           f"another version of base.fvecs? Recall would be wrong.")
    # print(f"{dataset}: {len(xb)} base vectors, {len(xq)} queries, "
    #       f"{xb.shape[1]} dimensions, k={k} (from the ground truth)")
    return xb, xq, gt

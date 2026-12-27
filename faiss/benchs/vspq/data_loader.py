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


def load_for_faiss(dataset, k, nq=None):
    """Data in the types that Faiss needs, with the first k true neighbors"""
    xb, xq, gt = get_data_generic(dataset)
    if xb.shape[1] != xq.shape[1] or len(xq) != len(gt):
        raise ValueError(f"sizes do not match: {xb.shape=} {xq.shape=} {gt.shape=}")
    if gt.shape[1] < k:
        raise ValueError(f"ground truth has {gt.shape[1]} neighbors, need {k=}")
    xq, gt = xq[:nq], gt[:nq, :k]
    xb = np.ascontiguousarray(xb, dtype='float32')
    xq = np.ascontiguousarray(xq, dtype='float32')
    gt = np.ascontiguousarray(gt, dtype='int64')

    # check a few queries: VSPQ is run with L2 distances on these vectors
    n = min(20, len(xq))
    _, exact = faiss.knn(xq[:n], xb, k)
    agree = faiss.eval_intersection(exact, gt[:n]) / (n * k)
    if agree < 0.95:
        print(f"WARNING: the ground truth agrees with exact L2 search for only "
              f"{agree:.0%} of neighbors. Is it for another metric, or for "
              f"another version of base.fvecs? Recall would be wrong.")
    print(f"{dataset}: {len(xb)} base vectors, {len(xq)} queries, "
          f"{xb.shape[1]} dimensions")
    return xb, xq, gt

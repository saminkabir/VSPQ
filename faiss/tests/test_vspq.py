# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import itertools
import os
import tempfile
import unittest

import faiss
import numpy as np
from faiss.contrib import factory_tools


def make_data(d, nt, nb, nq, seed=123):
    """Gaussian with a decaying spectrum, rotated and shifted"""
    rs = np.random.RandomState(seed)
    x = rs.randn(nt + nb + nq, d) / np.sqrt(np.arange(1, d + 1))
    rot, _ = np.linalg.qr(rs.randn(d, d))
    x = (x @ rot + rs.randn(d)).astype("float32")
    return x[:nt], x[nt : nt + nb], x[nt + nb :]


def dims_of(index):
    return faiss.vector_to_array(index.vspq.subspace_dims)


class TestPartition(unittest.TestCase):
    def test_dp_is_optimal(self):
        """compare with the enumeration of all the partitions"""
        d, M, w = 9, 3, 5
        rs = np.random.RandomState(0)
        for _ in range(20):
            costs = rs.rand(d, w).astype("float32")
            var = np.sort(rs.rand(d).astype("float32"))[::-1] * 0.5

            def objective(dims):
                ofs = np.cumsum([0] + list(dims))
                return var[ofs[-1] :].sum() + sum(
                    costs[o, s - 1] for o, s in zip(ofs, dims)
                )

            best = min(
                objective(dims)
                for dims in itertools.product(range(1, w + 1), repeat=M)
                if sum(dims) <= d
            )
            c, v = faiss.Float32Vector(), faiss.Float32Vector()
            faiss.copy_array_to_vector(costs.ravel(), c)
            faiss.copy_array_to_vector(var.copy(), v)
            dims = faiss.VariableSubspaceQuantizer.optimal_partition(
                d, M, w, c, v
            )
            dims = [dims.at(i) for i in range(M)]
            self.assertAlmostEqual(objective(dims), best, places=5)

    def test_beats_uniform(self):
        xt, xb, _ = make_data(32, 5000, 1000, 0)
        errs = {}
        for name in "optimal", "uniform":
            index = faiss.IndexVSPQ(32, 8)
            index.vspq.partition_type = getattr(
                faiss.VariableSubspaceQuantizer, "Partition_" + name
            )
            index.train(xt)
            errs[name] = ((index.sa_decode(index.sa_encode(xb)) - xb) ** 2).sum()
        self.assertLess(errs["optimal"], 0.95 * errs["uniform"])

    def test_custom(self):
        xt, xb, xq = make_data(16, 2000, 500, 10)
        index = faiss.IndexVSPQ(16, 4)
        index.vspq.partition_type = index.vspq.Partition_custom
        faiss.copy_array_to_vector(
            np.array([1, 2, 3, 4], dtype="int32"), index.vspq.custom_dims
        )
        index.train(xt)
        self.assertEqual(index.vspq.d_retained, 10)
        self.assertEqual(sorted(dims_of(index)), [1, 2, 3, 4])

    def test_bad_args(self):
        self.assertRaises(RuntimeError, faiss.IndexVSPQ, 16, 17)
        self.assertRaises(RuntimeError, faiss.IndexVSPQ, 16, 4, 0)
        self.assertRaises(
            RuntimeError, faiss.IndexVSPQ, 16, 4, 8, faiss.METRIC_L1
        )
        xt, _, _ = make_data(16, 255, 0, 0)
        self.assertRaises(RuntimeError, faiss.IndexVSPQ(16, 4).train, xt)


class TestSearch(unittest.TestCase):
    def do_test(self, metric=faiss.METRIC_L2, nbits=8, k=10, drop=False):
        d, M = 32, 8
        xt, xb, xq = make_data(d, 3000, 2001, 20)
        index = faiss.IndexVSPQ(d, M, nbits, metric)
        # fixed widths, to save the training time of the partition
        index.vspq.partition_type = index.vspq.Partition_custom
        dims = [2] * 8 if drop else [1, 2, 3, 4, 5, 5, 6, 6]
        faiss.copy_array_to_vector(
            np.array(dims, dtype="int32"), index.vspq.custom_dims
        )
        index.train(xt)
        index.add(xb)

        # reference: exact search on the decoded vectors
        ref = faiss.IndexFlat(d, metric)
        ref.add(index.reconstruct_n(0, index.ntotal))
        Dref, Iref = ref.search(xq, k)
        stats = faiss.cvar.indexVSPQ_stats

        for interval in 1, 3, 4, 100:
            index.check_interval = interval
            stats.reset()
            D, I = index.search(xq, k)
            np.testing.assert_allclose(D, Dref, rtol=1e-4, atol=1e-4)
            self.assertGreater((I == Iref).mean(), 0.99)
            self.assertEqual(stats.ncode, len(xq) * len(xb))
            if metric == faiss.METRIC_L2 and interval < 100:
                self.assertLess(stats.nlookup, 0.9 * stats.ncode * M)

        # early stopping does not change the results
        params = faiss.SearchParametersVSPQ(early_stop=False)
        stats.reset()
        D2, I2 = index.search(xq, k, params=params)
        np.testing.assert_allclose(D, D2, rtol=1e-5, atol=1e-5)
        self.assertGreater((I == I2).mean(), 0.99)
        self.assertEqual(stats.nlookup, stats.ncode * M)

        # distance computer
        dc = index.get_distance_computer()
        dc.set_query(faiss.swig_ptr(xq))
        np.testing.assert_allclose(dc(int(I[0, 0])), D[0, 0], rtol=1e-4)

    def test_L2(self):
        self.do_test()

    def test_L2_k1(self):
        self.do_test(k=1)

    def test_L2_reservoir(self):
        self.do_test(k=150)

    def test_L2_4bit(self):
        self.do_test(nbits=4)

    def test_L2_4bit_odd(self):
        """the last byte contains only one code"""
        xt, xb, xq = make_data(16, 1000, 1003, 20)
        index = faiss.index_factory(16, "VSPQ7x4")
        index.train(xt)
        index.add(xb)
        ref = faiss.IndexFlatL2(16)
        ref.add(index.reconstruct_n(0, index.ntotal))
        Dref, _ = ref.search(xq, 10)
        for early_stop in False, True:
            params = faiss.SearchParametersVSPQ(early_stop=early_stop)
            D, _ = index.search(xq, 10, params=params)
            np.testing.assert_allclose(D, Dref, rtol=1e-4, atol=1e-4)

    def test_L2_10bit(self):
        self.do_test(nbits=10)

    def test_L2_dropped_components(self):
        self.do_test(drop=True)

    def test_IP(self):
        self.do_test(metric=faiss.METRIC_INNER_PRODUCT)

    def test_IP_dropped_components(self):
        self.do_test(metric=faiss.METRIC_INNER_PRODUCT, drop=True)

    def test_range_and_selector(self):
        xt, xb, xq = make_data(32, 2000, 1000, 10)
        index = faiss.IndexVSPQ(32, 8)
        index.train(xt)
        index.add(xb)
        dis = ((xq[:, None] - index.reconstruct_n(0, 1000)[None]) ** 2).sum(2)
        radius = float(np.median(dis))
        lims, D, I = index.range_search(xq, radius)
        for q in range(len(xq)):
            ref = np.where(dis[q] < radius)[0]
            np.testing.assert_array_equal(
                np.sort(I[lims[q] : lims[q + 1]]), ref
            )
        sel = faiss.IDSelectorRange(100, 300)
        for params in (
            faiss.SearchParameters(sel=sel),
            faiss.SearchParametersVSPQ(sel=sel, early_stop=False),
        ):
            _, I = index.search(xq, 5, params=params)
            np.testing.assert_array_equal(
                np.sort(I, axis=1),
                np.sort(100 + dis[:, 100:300].argsort(1)[:, :5], axis=1),
            )


class TestSIMDLevels(unittest.TestCase):
    """all the SIMD levels should give the same results"""

    def do_test(self, key):
        xt, xb, xq = make_data(32, 2000, 5001, 20)
        index = faiss.index_factory(32, key)
        index.vspq.cost_niter = 1
        index.train(xt)
        level = faiss.SIMDConfig.get_level()
        if not faiss.SIMDConfig.is_simd_level_available(faiss.SIMDLevel_NONE):
            self.skipTest("this build supports only one SIMD level")

        def run():
            index.reset()
            index.add(xb)
            codes = index.sa_encode(xb) if not index.two_stage else None
            return codes, [index.search(xq, k) for k in (1, 10, 200)]

        try:
            faiss.SIMDConfig.set_level(faiss.SIMDLevel_NONE)
            codes_ref, ref = run()
            for other in (
                faiss.SIMDLevel_AVX2,
                faiss.SIMDLevel_AVX512,
                faiss.SIMDLevel_ARM_NEON,
            ):
                # never select a level that the CPU does not have
                if not faiss.SIMDConfig.is_simd_level_available(other):
                    continue
                faiss.SIMDConfig.set_level(other)
                codes, res = run()
                np.testing.assert_array_equal(codes, codes_ref)
                for (D, I), (Dref, Iref) in zip(res, ref):
                    np.testing.assert_array_equal(I, Iref)
                    np.testing.assert_allclose(D, Dref, rtol=1e-4)
        finally:
            faiss.SIMDConfig.set_level(level)

    def test_8bit(self):
        self.do_test("VSPQ12")

    def test_4bit(self):
        self.do_test("VSPQ24x4")

    def test_two_stage(self):
        self.do_test("VSPQ12ts")


class TestTwoStage(unittest.TestCase):
    def do_test(self, metric=faiss.METRIC_L2, k=10):
        d = 32
        xt, xb, xq = make_data(d, 3000, 2001, 20)
        index = faiss.IndexVSPQ(d, 12, 8, metric, True)
        index.vspq.cost_niter = 1
        index.train(xt)
        index.add(xb)
        # same memory as one stage
        self.assertEqual(index.sa_code_size(), 12)
        self.assertEqual(index.coarse.code_size + index.code_size, 12)

        # reference: exact search on the decoded vectors
        decoded = index.reconstruct_n(0, index.ntotal)
        np.testing.assert_allclose(
            decoded, index.sa_decode(index.sa_encode(xb)), atol=1e-5
        )
        ref = faiss.IndexFlat(d, metric)
        ref.add(decoded)
        Dref, Iref = ref.search(xq, k)

        # all the vectors are candidates
        index.k_factor = len(xb) / k
        D, I = index.search(xq, k)
        np.testing.assert_allclose(D, Dref, rtol=1e-4, atol=1e-4)
        self.assertGreater((I == Iref).mean(), 0.99)

        # 10 * k candidates
        params = faiss.SearchParametersVSPQ(k_factor=10)
        stats = faiss.cvar.indexVSPQ_stats
        stats.reset()
        D, I = index.search(xq, k, params=params)
        self.assertEqual(stats.nrerank, len(xq) * k * 10)
        inter = faiss.eval_intersection(I, Iref) / Iref.size
        self.assertGreater(inter, 0.9)

        # the residual codes improve on the first stage
        dc = index.get_distance_computer()
        dc.set_query(faiss.swig_ptr(xq))
        np.testing.assert_allclose(dc(int(I[0, 0])), D[0, 0], rtol=1e-4)

    def test_L2(self):
        self.do_test()

    def test_IP(self):
        self.do_test(metric=faiss.METRIC_INNER_PRODUCT)

    def test_error_decreases(self):
        """the second stage reduces the error, on all the components"""
        xt, xb, _ = make_data(32, 3000, 1000, 0)
        errs = []
        for key in "VSPQ7ts12_24", "VSPQ12ts12_24":
            index = faiss.index_factory(32, key)
            index.vspq.cost_niter = 1
            index.train(xt)
            self.assertEqual(index.coarse.d, 24)
            errs.append(((index.sa_decode(index.sa_encode(xb)) - xb) ** 2).sum())
        self.assertLess(errs[1], 0.8 * errs[0])

    def test_modify(self):
        """operations that have to keep both stages in sync"""
        xt, xb, xq = make_data(32, 2000, 1000, 10)
        index = faiss.index_factory(32, "VSPQ12ts")
        index.vspq.cost_niter = 1
        index.train(xt)
        index.add(xb)
        ref = index.reconstruct_n(0, 1000)

        def check(index2, ids):
            self.assertEqual(index2.ntotal, len(ids))
            self.assertEqual(index2.coarse.ntotal, len(ids))
            np.testing.assert_allclose(
                index2.reconstruct_n(0, len(ids)), ref[ids], atol=1e-5
            )
            flat = faiss.IndexFlatL2(32)
            flat.add(ref[ids])
            index2.k_factor = 100
            np.testing.assert_allclose(
                index2.search(xq, 5)[0], flat.search(xq, 5)[0], rtol=1e-3
            )

        ids = np.arange(1000)
        # standalone codes
        index2 = faiss.clone_index(index)
        index2.reset()
        index2.add_sa_codes(index.sa_encode(xb))
        check(index2, ids)
        # remove
        index2.remove_ids(faiss.IDSelectorRange(100, 333))
        kept = np.hstack([ids[:100], ids[333:]])
        check(index2, kept)
        # merge
        index3 = faiss.clone_index(index)
        index2.merge_from(index3)
        self.assertEqual(index3.ntotal, 0)
        check(index2, np.hstack([kept, ids]))
        # permute
        perm = np.random.RandomState(0).permutation(1000)
        index.permute_entries(perm)
        check(index, perm)

    def test_selector(self):
        xt, xb, xq = make_data(32, 2000, 1000, 10)
        index = faiss.index_factory(32, "VSPQ12ts")
        index.vspq.cost_niter = 1
        index.train(xt)
        index.add(xb)
        sel = faiss.IDSelectorRange(100, 200)
        params = faiss.SearchParametersVSPQ(sel=sel, k_factor=20)
        _, I = index.search(xq, 5, params=params)
        ref = index.reconstruct_n(0, 1000)
        dis = ((xq[:, None] - ref[None, 100:200]) ** 2).sum(2)
        np.testing.assert_array_equal(I, 100 + dis.argsort(1)[:, :5])
        # range search is exhaustive
        dis = ((xq[:, None] - ref[None]) ** 2).sum(2)
        radius = float(np.median(dis))
        lims, _, I = index.range_search(xq, radius)
        np.testing.assert_array_equal(np.diff(lims), (dis < radius).sum(1))

    def test_bad_args(self):
        l2 = faiss.METRIC_L2
        for args in (
            (32, 12, 4, l2, True),  # nbits
            (32, 1, 8, l2, True),  # not enough bytes
            (32, 12, 8, l2, True, 11),  # odd
            (32, 12, 8, l2, True, 24),  # no bytes left for the residual
            (32, 12, 8, l2, True, 16, 24),  # not a multiple
            (32, 12, 8, l2, False, 16),  # one stage
        ):
            self.assertRaises(RuntimeError, faiss.IndexVSPQ, *args)


class TestInterop(unittest.TestCase):
    factory_key = "VSPQ8"
    trained_key = "VSPQ8x8"

    def setUp(self):
        self.xt, self.xb, self.xq = make_data(32, 2000, 1000, 10)
        self.index = faiss.index_factory(32, self.factory_key)
        self.index.vspq.cost_niter = 1
        self.index.train(self.xt)
        self.index.add(self.xb)

    def check_same(self, index2):
        self.assertIsInstance(index2, faiss.IndexVSPQ)
        D, I = self.index.search(self.xq, 5)
        D2, I2 = index2.search(self.xq, 5)
        np.testing.assert_array_equal(I, I2)
        np.testing.assert_array_equal(D, D2)
        # the codec still works
        np.testing.assert_array_equal(
            self.index.sa_encode(self.xq), index2.sa_encode(self.xq)
        )

    def test_factory(self):
        self.assertIsInstance(self.index, faiss.IndexVSPQ)
        key = factory_tools.reverse_index_factory(self.index)
        self.assertEqual(key, self.trained_key)
        self.assertEqual(factory_tools.get_code_size(32, key), 8)
        self.assertEqual(faiss.index_factory(32, key).sa_code_size(), 8)

    def test_serialize(self):
        self.check_same(
            faiss.deserialize_index(faiss.serialize_index(self.index))
        )

    def test_file_io(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fname = os.path.join(tmpdir, "vspq.index")
            faiss.write_index(self.index, fname)
            self.check_same(faiss.read_index(fname))

    def test_serialize_untrained(self):
        index = faiss.index_factory(32, self.factory_key)
        index2 = faiss.deserialize_index(faiss.serialize_index(index))
        index2.vspq.cost_niter = 1
        index2.train(self.xt)
        index2.add(self.xb)
        self.check_same(index2)

    def test_clone(self):
        self.check_same(faiss.clone_index(self.index))

    def test_hnsw_storage(self):
        index = faiss.IndexHNSW(self.index, 16)
        index.is_trained = True
        self.index.reset()
        index.add(self.xb)
        index.hnsw.efSearch = 200
        _, I = index.search(self.xq, 5)
        _, Iref = self.index.search(self.xq, 5)
        self.assertGreater((I == Iref).mean(), 0.9)

    def test_ivf_coarse_quantizer(self):
        quantizer = faiss.index_factory(32, self.factory_key)
        quantizer.vspq.cost_niter = 1
        quantizer.train(self.xt)
        index = faiss.IndexIVFFlat(quantizer, 32, 10)
        index.train(self.xt)
        index.add(self.xb)
        index.nprobe = 10
        _, I = index.search(self.xq, 5)
        ref = faiss.IndexFlatL2(32)
        ref.add(self.xb)
        np.testing.assert_array_equal(I, ref.search(self.xq, 5)[1])


class TestInteropTwoStage(TestInterop):
    factory_key = "VSPQ8ts"
    trained_key = "VSPQ8ts10_20"

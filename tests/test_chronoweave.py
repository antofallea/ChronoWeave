import concurrent.futures
import tempfile
import unittest
from pathlib import Path

from chronoweave import ChronoWeave, ScoringWeights, faiss_available
from chronoweave.evidence import score_components


class ChronoWeaveTests(unittest.TestCase):
    def setUp(self):
        self.store = ChronoWeave(
            3,
            backend="lsh",
            backend_options={"planes": 4, "temporal_width": 10, "probe_radius": 4, "seed": 2},
            decay=0.0,
        )

    def test_insert_normalizes_and_retrieves(self):
        self.store.upsert("a", [3, 0, 0], 12, payload={"topic": "a"}, support=4)
        hit = self.store.query([1, 0, 0], now=12, k=1)[0]
        record = self.store.get("a")
        self.assertEqual(hit.key, "a")
        self.assertAlmostEqual(sum(x * x for x in record.vector), 1.0)
        self.assertAlmostEqual(hit.cosine, 1.0)

    def test_source_aggregation_caps_correlated_sources(self):
        self.store.upsert("claim", [1, 0, 0], 10, support=4, source_id="wire-a", source_group="wire")
        self.store.upsert("claim", [1, 0, 0], 11, support=7, source_id="wire-b", source_group="wire")
        self.store.upsert("claim", [1, 0, 0], 12, support=3, source_id="lab", source_group="lab")
        record = self.store.get("claim")
        self.assertEqual(record.support, 10.0)  # max(4, 7) for wire + 3 for lab
        self.assertEqual(len(record.sources), 3)

    def test_same_source_observations_accumulate(self):
        self.store.upsert("claim", [1, 0, 0], 10, support=2, source_id="lab")
        self.store.upsert("claim", [1, 0, 0], 11, support=3, contradiction=1, source_id="lab")
        record = self.store.get("claim")
        self.assertEqual(record.support, 5.0)
        self.assertEqual(record.contradiction, 1.0)
        self.assertEqual(record.sources["lab"].observations, 2)

    def test_content_version_is_deterministic_not_arrival_order(self):
        self.store.upsert("a", [1, 0, 0], 10, mutation_id="z")
        self.store.upsert("a", [0, 1, 0], 10, mutation_id="a")
        self.assertAlmostEqual(self.store.get("a").vector[0], 1.0)
        self.store.upsert("a", [0, 1, 0], 11, mutation_id="b")
        self.assertAlmostEqual(self.store.get("a").vector[1], 1.0)

    def test_temporal_filter_prunes_old_lsh_bins(self):
        self.store.upsert("old", [1, 0, 0], 5, support=10)
        self.store.upsert("new", [1, 0, 0], 25, support=2)
        hits, trace = self.store.query([1, 0, 0], now=30, min_timestamp=20, with_trace=True)
        self.assertEqual([hit.key for hit in hits], ["new"])
        self.assertEqual(trace.candidates_examined, 1)
        self.assertEqual(trace.candidates_after_time_filter, 1)

    def test_score_components_are_monotonic(self):
        semantic = ScoringWeights(semantic=1, recency=0, evidence=0, support=0)
        low = score_components(cosine=0.2, age=0, support=1, contradiction=0, decay=0.1, prior=1, support_half_saturation=5, weights=semantic)[0]
        high = score_components(cosine=0.8, age=0, support=1, contradiction=0, decay=0.1, prior=1, support_half_saturation=5, weights=semantic)[0]
        self.assertGreater(high, low)
        temporal = ScoringWeights(semantic=0, recency=1, evidence=0, support=0)
        fresh = score_components(cosine=0, age=1, support=1, contradiction=0, decay=0.1, prior=1, support_half_saturation=5, weights=temporal)[0]
        old = score_components(cosine=0, age=10, support=1, contradiction=0, decay=0.1, prior=1, support_half_saturation=5, weights=temporal)[0]
        self.assertGreater(fresh, old)
        evidence = ScoringWeights(semantic=0, recency=0, evidence=1, support=0)
        supported = score_components(cosine=0, age=0, support=10, contradiction=0, decay=0.1, prior=1, support_half_saturation=5, weights=evidence)[0]
        disputed = score_components(cosine=0, age=0, support=10, contradiction=20, decay=0.1, prior=1, support_half_saturation=5, weights=evidence)[0]
        self.assertGreater(supported, disputed)
        support_weight = ScoringWeights(semantic=0, recency=0, evidence=0, support=1)
        little = score_components(cosine=0, age=0, support=1, contradiction=0, decay=0.1, prior=1, support_half_saturation=5, weights=support_weight)[0]
        much = score_components(cosine=0, age=0, support=10, contradiction=0, decay=0.1, prior=1, support_half_saturation=5, weights=support_weight)[0]
        self.assertGreater(much, little)

    def test_idempotent_mutation_is_applied_once(self):
        self.assertTrue(self.store.upsert("a", [1, 0, 0], 10, support=2, mutation_id="event-1"))
        self.assertFalse(self.store.upsert("a", [1, 0, 0], 10, support=2, mutation_id="event-1"))
        self.assertEqual(self.store.get("a").support, 2.0)

    def test_wal_recovery_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            initial = ChronoWeave(2, storage_path=directory)
            initial.upsert("a", [1, 0], 10, support=2, source_id="s1", mutation_id="one")
            initial.upsert("a", [1, 0], 11, support=3, source_id="s2", mutation_id="two")
            recovered = ChronoWeave(2, storage_path=directory)
            self.assertEqual(recovered.get("a").support, 5.0)
            recovered.checkpoint()
            after_checkpoint = ChronoWeave(2, storage_path=directory)
            self.assertEqual(after_checkpoint.get("a").support, 5.0)
            self.assertEqual(after_checkpoint.get("a").updates, 2)
            after_checkpoint.validate()

    def test_cooperative_writers_exchange_wal_mutations_via_sync(self):
        with tempfile.TemporaryDirectory() as directory:
            left = ChronoWeave(2, storage_path=directory)
            right = ChronoWeave(2, storage_path=directory)
            left.upsert("claim", [1, 0], 10, support=2, source_id="left", mutation_id="left-1")
            self.assertEqual(right.sync(), 1)
            right.upsert("claim", [1, 0], 11, support=3, source_id="right", mutation_id="right-1")
            self.assertEqual(left.sync(), 1)
            self.assertEqual(left.get("claim").support, 5.0)
            self.assertEqual(right.get("claim").support, 5.0)
            left.validate()
            right.validate()

    def test_threaded_updates_are_linearizable_and_deterministic(self):
        store = ChronoWeave(2, backend="flat")

        def contribute(index):
            vector = [0, 1] if index == 19 else [1, 0]
            return store.upsert(
                "shared", vector, index, support=1, source_id=f"source-{index}", mutation_id=f"m-{index}"
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(contribute, range(20)))
        record = store.get("shared")
        self.assertTrue(all(results))
        self.assertEqual(record.support, 20.0)
        self.assertEqual(record.updates, 20)
        self.assertEqual(record.timestamp, 19.0)
        self.assertAlmostEqual(record.vector[1], 1.0)
        store.validate()

    @unittest.skipUnless(faiss_available(), "optional faiss extra is not installed")
    def test_faiss_backends_conform_to_public_api(self):
        for backend in ("faiss-flat", "faiss-hnsw"):
            with self.subTest(backend=backend):
                store = ChronoWeave(2, backend=backend)
                store.upsert("a", [1, 0], 10, support=10)
                store.upsert("b", [0, 1], 10, support=10)
                hit = store.query([1, 0], now=10, k=1)[0]
                self.assertEqual(hit.key, "a")
                store.validate()


if __name__ == "__main__":
    unittest.main()

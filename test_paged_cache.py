import unittest

from paged_cache import PagedCache


class PagedCacheTests(unittest.TestCase):
    def test_matching_prefix_shares_only_complete_blocks_and_reclaims(self):
        cache = PagedCache(block_size=2, block_count=4)
        self.assertEqual(cache.start("a", ["a", "b", "c"], context="model"), 0)
        self.assertEqual(cache.start("b", ["a", "b", "d"], context="model"), 2)
        self.assertEqual(cache.requests["a"].blocks[0], cache.requests["b"].blocks[0])
        cache.append("a", ["e"])
        self.assertEqual(cache.tokens_for("a"), ["a", "b", "c", "e"])
        self.assertEqual(cache.tokens_for("b"), ["a", "b", "d"])
        cache.release("a")
        self.assertEqual(cache.free_blocks, 2)
        self.assertEqual(cache.tokens_for("b"), ["a", "b", "d"])
        cache.release("b")
        self.assertEqual(cache.free_blocks, 4)

    def test_matching_middle_or_different_context_never_shares(self):
        cache = PagedCache(block_size=2, block_count=5)
        cache.start("a", ["a", "b", "c", "d"], context="model-a")
        self.assertEqual(cache.start("b", ["c", "d"], context="model-a"), 0)
        self.assertEqual(cache.start("c", ["a", "b"], context="model-b"), 0)
        self.assertEqual(len(cache.blocks), 4)

    def test_exhaustion_leaves_requests_and_pool_unchanged(self):
        cache = PagedCache(block_size=2, block_count=2)
        cache.start("a", ["a", "b", "c"], context="model")
        with self.assertRaises(MemoryError):
            cache.append("a", ["d", "e"])
        self.assertEqual(cache.tokens_for("a"), ["a", "b", "c"])
        with self.assertRaises(MemoryError):
            cache.start("b", ["a", "b", "x"], context="model")
        self.assertNotIn("b", cache.requests)
        self.assertEqual(cache.blocks[cache.requests["a"].blocks[0]].references, 1)

    def test_partial_prefix_is_not_shared(self):
        cache = PagedCache(block_size=3, block_count=3)
        cache.start("a", ["a", "b"], context="model")
        self.assertEqual(cache.start("b", ["a", "b", "c"], context="model"), 0)
        self.assertNotEqual(cache.requests["a"].blocks[0], cache.requests["b"].blocks[0])

    def test_invalid_sizes_and_duplicate_request(self):
        for block_size, block_count in [(0, 1), (1, 0), (-1, 1)]:
            with self.assertRaises(ValueError):
                PagedCache(block_size, block_count)
        cache = PagedCache(2, 1)
        cache.start("a", [], context="model")
        with self.assertRaises(ValueError):
            cache.start("a", [], context="model")


if __name__ == "__main__":
    unittest.main()

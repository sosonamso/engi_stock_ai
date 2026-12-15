import unittest
import numpy as np

from .capacity import limit, miss


class Capacity(unittest.TestCase):
    def test_unfilled_does_not_add_weaker_names(self):
        base = [[0, 1, 2, 3], [4, 5, 6], ()]
        k = np.array([1, 0, 1, 1, 0, 0, 1], bool)
        spec = limit(base, 2, .1)
        sparse, _, kw = miss(spec, k)
        self.assertEqual(sparse, [[0], [], []])
        self.assertEqual(kw, {'slots': 2, 'unit': .1})
        self.assertEqual(base[0], [0, 1, 2, 3])
        self.assertEqual(spec[0][1], [4, 5])

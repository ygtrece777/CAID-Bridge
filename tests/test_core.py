import hashlib
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "detector"))
from grade import ranks
from exponent35 import exponent
from detect import load_file


class TestCore(unittest.TestCase):
    def test_frozen_files(self):
        for line in (ROOT / 'detector/SHA256SUMS').read_text().splitlines():
            expected, name = line.split('  ', 1)
            if not name.startswith('models/'):
                content = (ROOT / 'detector' / name).read_bytes()
                self.assertEqual(hashlib.sha256(content).hexdigest(), expected, name)

    def test_auc_and_ties(self):
        self.assertEqual(ranks([0, 1], [1, 2]), .875)
        self.assertEqual(ranks([1], [0]), 0)
        self.assertEqual(ranks([2], [2]), .5)

    def test_exponent(self):
        counts = np.array([[1, 1, 2, 8], [3, 3, 3, 3]])
        np.testing.assert_allclose(exponent(counts), [2., 3.])

    def test_demo(self):
        cases = load_file(ROOT / 'detector/demo.jsonl')
        self.assertEqual(len(cases), 4)
        self.assertTrue(all(set(x) == {'domain','text','id'} for x in cases))


if __name__ == '__main__':
    unittest.main()

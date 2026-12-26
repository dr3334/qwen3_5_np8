"""注入截断、换序、输出错位，确保边界回归会失败，不使用板端计时。"""
import unittest
from check_prefill import BOUNDARY, boundary_result


class BoundaryTest(unittest.TestCase):
    def test_mismatch(self):
        for mode, lengths in BOUNDARY.items():
            rows = [dict(prompt=n, decode=1, generated=[n, n + 1]) for n in lengths * 2]
            self.assertEqual(boundary_result(mode, rows, rows)['equal'], 2 * len(lengths))
            for bad in (rows[:-1], rows[::-1], [*rows[:-1], dict(rows[-1], decode=2)],
                        [*rows[:-1], dict(rows[-1], generated=[2, 1])]):
                with self.subTest(mode=mode), self.assertRaises(ValueError):
                    boundary_result(mode, rows, bad)


if __name__ == '__main__':
    unittest.main()

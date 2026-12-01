import unittest
import numpy as np
from model.integer import gemm, wave_cycles, wrap32


class IntegerReferenceTests(unittest.TestCase):
    def test_worked_example(self):
        self.assertEqual(gemm([[1, 2], [3, 4]], [[5, 6], [7, 8]]).tolist(),
                         [[19, 22], [43, 50]])

    def test_bias_wrap_relu_and_rounding(self):
        self.assertEqual(wrap32(2147483648).item(), -2147483648)
        self.assertEqual(gemm([[1]], [[1, -1, -128, 127]], bias=[2147483647, 0, 0, 0],
                              relu=True).tolist(), [[0, 0, 0, 127]])
        self.assertEqual(gemm([[1]], [[-3, -1, 1, 3]], int8=True, shift=1).tolist(),
                         [[-2, -1, 1, 2]])
        self.assertEqual(gemm([[-128]], [[-128, 127]], int8=True).tolist(), [[127, -128]])
        self.assertEqual(gemm([[-128]], [[-128]], int8=True, multiplier=2147483647,
                              shift=63).tolist(), [[0]])

    def test_formula(self):
        self.assertEqual(wave_cycles(4, 4, 4, 4), 10)
        self.assertEqual(wave_cycles(5, 3, 9, 4), 39)


if __name__ == "__main__":
    unittest.main()

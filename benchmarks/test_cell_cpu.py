import unittest

import numpy as np

from cell_cpu import attention, norm, rotate, unpack


class CPUChecks(unittest.TestCase):
    def test_unpack(self):
        bits = np.array([0x3f80, 0x4000, 0xc000], dtype=np.uint16)
        np.testing.assert_equal(unpack(bits), [1, 2, -2])

    def test_incremental_attention(self):
        rng = np.random.default_rng(124)
        q = rng.normal(size=(17, 8, 4)).astype('f')
        k = rng.normal(size=(17, 2, 4)).astype('f')
        v = rng.normal(size=(17, 2, 4)).astype('f')
        for window in (4, 17):
            full = attention(q, k, v, window)
            for i in range(len(q)):
                left = max(0, i+1-window)
                step = attention(q[i:i+1], k[left:i+1], v[left:i+1], window)
                np.testing.assert_allclose(full[i], step[0], atol=1e-6)

    def test_proportional_rotation(self):
        x = norm(np.arange(1024, dtype='f').reshape(2, 1, 512))
        rotated = rotate(x.copy(), np.array([0, 5]))
        np.testing.assert_equal(rotated[0], x[0])
        np.testing.assert_equal(rotated[..., 64:256], x[..., 64:256])
        np.testing.assert_allclose((rotated**2).sum(-1), (x**2).sum(-1), rtol=1e-6)

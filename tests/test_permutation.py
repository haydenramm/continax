import unittest

from continax.transforms import PermuteTransform

IMG_SIZE = 14
IMG_CHANS = 1


class TestPermutation(unittest.TestCase):
    def setUp(self):
        self.transform = PermuteTransform(img_size=IMG_SIZE, img_chans=IMG_CHANS)
        return super().setUp()

    def test_permutation(self):
        raise NotImplementedError

    def test_inverse_permutation(self):
        raise NotImplementedError

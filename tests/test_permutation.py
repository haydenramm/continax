import unittest

import torch

from continax.transforms import PermuteTransform

IMG_SIZE = 14
IMG_CHANS = 3


class TestPermutation(unittest.TestCase):
    def setUp(self):
        self.transform = PermuteTransform(img_size=IMG_SIZE, img_chans=IMG_CHANS)
        self.test_image = torch.randn((3, 14, 14), dtype=torch.float32)
        self.permuted_image = self.transform(self.test_image)
        return super().setUp()

    def test_permutation(self):
        self.assertEqual(self.permuted_image.shape, torch.Size((3, 14, 14)))
        self.assertIsInstance(self.permuted_image, torch.Tensor)
        self.assertEqual(self.permuted_image.dtype, torch.float32)

    def test_inverse_permutation(self):

        perm = self.transform.permutation

        def inverse_permutation(perm):
            inv = torch.empty_like(perm)
            inv[perm] = torch.arange(perm.size(0), device=perm.device)
            return inv

        inv_perm = inverse_permutation(perm)
        reversed_img = self.permuted_image.view(-1)[inv_perm]
        reversed_img = reversed_img.view(IMG_CHANS, IMG_SIZE, IMG_SIZE)

        self.assertEqual(reversed_img.shape, torch.Size((3, 14, 14)))
        self.assertIsInstance(reversed_img, torch.Tensor)
        self.assertEqual(reversed_img.dtype, torch.float32)
        self.assertTrue(torch.equal(reversed_img, self.test_image))

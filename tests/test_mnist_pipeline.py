import unittest

import jax.numpy as jnp
import jax.random as jr
from torch.utils.data import DataLoader, Dataset

from continax.benchmarks import *
from continax.transforms import PermuteTransform

BATCH_SIZE = 256
DOWNSAMPLE_SIZE = 14
SPLIT_MNIST = SplitMNIST(
    data_path="./data",
    download=False,
    train=True,
    batch_size=BATCH_SIZE,
    downsample_size=DOWNSAMPLE_SIZE,
    classes_list=[[0, 1], [2, 3]],
)
PERMUTED_MNIST = PermutedMNIST(
    batch_size=BATCH_SIZE,
    data_path="./data",
    train=False,
    download=False,
    seed=42,
    ptasks=2,
    downsample_size=DOWNSAMPLE_SIZE,
)


class TestMNISTPipeline(unittest.TestCase):
    def setUp(self):

        return super().setUp()

    def test_downsample_transform(self):
        downsampled_pmnist_dloader_dict = PERMUTED_MNIST
        downsampled_smnist_dloader_dict = SPLIT_MNIST

        expected_downsample_size = (
            self.batch_size,
            1,
            self.downsample_size,
            self.downsample_size,
        )

        smnist_dloader = downsampled_smnist_dloader_dict[0]
        for i, (imgs, labels) in enumerate(smnist_dloader):
            if i < len(smnist_dloader) - 1:
                self.assertEqual(
                    imgs.shape,
                    expected_downsample_size,
                )
                self.assertEqual(jnp.shape(labels), (self.batch_size))

        pmnist_dloader = downsampled_pmnist_dloader_dict[0]
        for i, (imgs, labels) in enumerate(pmnist_dloader):
            if i < len(pmnist_dloader) - 1:
                self.assertEqual(imgs.shape, expected_downsample_size)
                self.assertEqual(labels.shape, (self.batch_size))

    def test_permute_transform(self):

        img = jr.normal(key=jr.key(0), shape=(1, 28, 28))
        p_transform = PermuteTransform(seed=42)
        permuted_img = p_transform(img)

        self.assertEqual(img.shape, permuted_img.shape)
        self.assertTrue(jnp.equal(img, p_transform.inverse_permutation(permuted_img)))

    def test_dataloaders_dict(self):
        pmnist_dloader_dict = PERMUTED_MNIST

        classes_list = self.d["INDICES"]
        self.assertIsInstance(classes_list, list)

        smnist_dloader_dict = SPLIT_MNIST

        self.assertIsInstance(smnist_dloader_dict, dict)
        self.assertIsInstance(pmnist_dloader_dict, dict)
        self.assertEqual(len(pmnist_dloader_dict), 3)
        self.assertEqual(len(smnist_dloader_dict), 5)

        for i, dloader in pmnist_dloader_dict.items():
            self.assertIsInstance(dloader, DataLoader)
            self.assertIsInstance(i, int)
            self.assertIsInstance(dloader.dataset, Dataset)
            self.assertEqual(len(dloader.dataset), 60000)
            self.assertEqual(len(dloader), jnp.ceil(60000 / self.batch_size))

        for i, dloader in smnist_dloader_dict.items():
            classes = classes_list[i]

            label_mask = jnp.isin(self.vanilla_mnist.targets, jnp.array(classes))
            indices = jnp.array([i for (i, x) in enumerate(label_mask) if x])

            self.assertIsInstance(dloader, DataLoader)
            self.assertIsInstance(i, int)
            self.assertIsInstance(dloader.dataset, Dataset)
            self.assertEqual(len(dloader.dataset), len(indices))
            self.assertEqual(len(dloader), jnp.ceil(len(indices) / self.batch_size))

    def test_minmax(self):

        permuted_set = PERMUTED_MNIST
        downsampled_permuted_set = PERMUTED_MNIST
        for (imgs, _), (imgs1, _), (imgs2, _) in zip(
            DataLoader(self.vanilla_mnist),
            DataLoader(permuted_set),
            DataLoader(downsampled_permuted_set),
        ):
            imgs_list = [imgs, imgs1, imgs2]
            for i in imgs_list:
                self.assertGreaterEqual(jnp.min(i), 0.0)
                self.assertLessEqual(jnp.max(i), 1.0)


if __name__ == "__main__":
    unittest.main()

import unittest

import jax.numpy as jnp
import torch
from torch.utils.data import DataLoader, Dataset

from continax.benchmarks import *

BATCH_SIZE = 256
DOWNSAMPLE_SIZE = 14
CLASSES_LIST = [[0, 1], [2, 3]]
PTASKS = 2
SPLIT_CIFAR10 = SplitCIFAR10(
    data_path="./data",
    download=False,
    train=True,
    batch_size=BATCH_SIZE,
    downsample_size=DOWNSAMPLE_SIZE,
    classes_list=CLASSES_LIST,
)
PERMUTED_CIFAR10 = PermutedCIFAR10(
    batch_size=BATCH_SIZE,
    data_path="./data",
    train=True,
    download=False,
    seed=42,
    ptasks=PTASKS,
    downsample_size=DOWNSAMPLE_SIZE,
)


class TestCIFAR10Pipeline(unittest.TestCase):
    def setUp(self):
        self.vanilla_cifar10 = get_vanilla_dataset(
            dset_name="cifar10", download=False, downsample_size=DOWNSAMPLE_SIZE
        )
        return super().setUp()

    def test_downsample_transform(self):
        downsampled_p_dloader_dict = PERMUTED_CIFAR10
        downsampled_s_dloader_dict = SPLIT_CIFAR10

        expected_downsample_size = (
            BATCH_SIZE,
            3,
            DOWNSAMPLE_SIZE,
            DOWNSAMPLE_SIZE,
        )

        s_dloader = downsampled_s_dloader_dict[0]
        for i, (imgs, labels) in enumerate(s_dloader):
            if i < len(s_dloader) - 1:
                self.assertEqual(
                    imgs.shape,
                    expected_downsample_size,
                )
                self.assertEqual(jnp.shape(labels), (BATCH_SIZE,))

        pmnist_dloader = downsampled_p_dloader_dict[0]
        for i, (imgs, labels) in enumerate(pmnist_dloader):
            if i < len(pmnist_dloader) - 1:
                self.assertEqual(imgs.shape, expected_downsample_size)
                self.assertEqual(labels.shape, (BATCH_SIZE,))

    def test_dataloaders_dict(self):
        p_dloader_dict = PERMUTED_CIFAR10
        s_dloader_dict = SPLIT_CIFAR10

        self.assertIsInstance(s_dloader_dict, dict)
        self.assertIsInstance(p_dloader_dict, dict)
        self.assertEqual(len(p_dloader_dict), PTASKS)
        self.assertEqual(len(s_dloader_dict), len(CLASSES_LIST))

        for i, dloader in p_dloader_dict.items():
            self.assertIsInstance(dloader, DataLoader)
            self.assertIsInstance(i, int)
            self.assertIsInstance(dloader.dataset, Dataset)
            self.assertEqual(len(dloader.dataset), 50000)
            self.assertEqual(len(dloader), jnp.ceil(50000 / BATCH_SIZE))

        for i, dloader in s_dloader_dict.items():
            classes = CLASSES_LIST[i]

            label_mask = torch.isin(
                torch.tensor(self.vanilla_cifar10.targets), torch.tensor(classes)
            )
            indices = torch.tensor([i for (i, x) in enumerate(label_mask) if x])

            self.assertIsInstance(dloader, DataLoader)
            self.assertIsInstance(i, int)
            self.assertIsInstance(dloader.dataset, Dataset)
            self.assertEqual(len(dloader.dataset), len(indices))
            self.assertEqual(len(dloader), jnp.ceil(len(indices) / BATCH_SIZE))

    def test_minmax(self):
        for permuted_set in PERMUTED_CIFAR10.values():
            for imgs, _ in permuted_set:
                self.assertGreaterEqual(jnp.min(imgs), 0.0)
                self.assertLessEqual(jnp.round(jnp.max(imgs), 6), 1.0)

        for split_set in SPLIT_CIFAR10.values():
            for imgs, _ in split_set:
                self.assertGreaterEqual(jnp.min(imgs), 0.0)
                self.assertLessEqual(jnp.round(jnp.max(imgs), 6), 1.0)


if __name__ == "__main__":
    unittest.main()

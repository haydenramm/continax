import unittest

import jax.numpy as jnp
import torch
from torch.utils.data import DataLoader, Dataset

from continax.benchmarks import *

BATCH_SIZE = 256
DOWNSAMPLE_SIZE = 14
PTASKS = 2
CLASSES_LIST = [[0, 1], [2, 3]]
SPLIT_CIFAR100 = SplitCIFAR100(
    data_path="./data",
    download=False,
    train=True,
    batch_size=BATCH_SIZE,
    downsample_size=DOWNSAMPLE_SIZE,
    classes_list=CLASSES_LIST,
)
PERMUTED_CIFAR100 = PermutedCIFAR100(
    batch_size=BATCH_SIZE,
    data_path="./data",
    train=True,
    download=False,
    seed=42,
    ptasks=PTASKS,
    downsample_size=DOWNSAMPLE_SIZE,
)


class TestCIFAR100Pipeline(unittest.TestCase):
    def setUp(self):
        self.vanilla_cifar100 = get_vanilla_dataset(
            dset_name="cifar100", download=False, downsample_size=DOWNSAMPLE_SIZE
        )
        return super().setUp()

    def test_downsample_transform(self):
        downsampled_p_dloader_dict = PERMUTED_CIFAR100
        downsampled_s_dloader_dict = SPLIT_CIFAR100

        expected_downsample_size = (
            BATCH_SIZE,
            3,
            DOWNSAMPLE_SIZE,
            DOWNSAMPLE_SIZE,
        )

        smnist_dloader = downsampled_s_dloader_dict[0]
        for i, (imgs, labels) in enumerate(smnist_dloader):
            if i < len(smnist_dloader) - 1:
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
        p_dloader_dict = PERMUTED_CIFAR100
        s_dloader_dict = SPLIT_CIFAR100

        self.assertIsInstance(s_dloader_dict, dict)
        self.assertIsInstance(p_dloader_dict, dict)
        self.assertEqual(len(p_dloader_dict), len(CLASSES_LIST))
        self.assertEqual(len(s_dloader_dict), PTASKS)

        for i, dloader in p_dloader_dict.items():
            self.assertIsInstance(dloader, DataLoader)
            self.assertIsInstance(i, int)
            self.assertIsInstance(dloader.dataset, Dataset)
            self.assertEqual(len(dloader.dataset), 50000)
            self.assertEqual(len(dloader), jnp.ceil(50000 / BATCH_SIZE))

        for i, dloader in s_dloader_dict.items():
            classes = CLASSES_LIST[i]

            label_mask = torch.isin(
                torch.tensor(self.vanilla_cifar100.targets), torch.tensor(classes)
            )
            indices = torch.tensor([i for (i, x) in enumerate(label_mask) if x])

            self.assertIsInstance(dloader, DataLoader)
            self.assertIsInstance(i, int)
            self.assertIsInstance(dloader.dataset, Dataset)
            self.assertEqual(len(dloader.dataset), len(indices))
            self.assertEqual(len(dloader), jnp.ceil(len(indices) / BATCH_SIZE))

    def test_minmax(self):

        for ploader in PERMUTED_CIFAR100.values():
            for imgs, _ in ploader:
                self.assertGreaterEqual(jnp.round(jnp.min(imgs), 6), 0.0)
                self.assertLessEqual(jnp.round(jnp.max(imgs), 6), 1.0)

        for sloader in SPLIT_CIFAR100.values():
            for imgs, _ in sloader:
                self.assertGreaterEqual(jnp.round(jnp.min(imgs), 6), 0.0)
                self.assertLessEqual(jnp.round(jnp.max(imgs), 6), 1.0)


if __name__ == "__main__":
    unittest.main()

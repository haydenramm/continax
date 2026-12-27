import unittest

import jax.numpy as jnp
import torch
from torch.utils.data import DataLoader, Dataset

from continax.benchmarks import *

BATCH_SIZE = 256
DOWNSAMPLE_SIZE = 14
PTASKS = 2
CLASSES_LIST = [[0, 1], [2, 3]]
SPLIT_MNIST = SplitMNIST(
    data_path="./data",
    download=False,
    train=True,
    batch_size=BATCH_SIZE,
    downsample_size=DOWNSAMPLE_SIZE,
    classes_list=CLASSES_LIST,
)
PERMUTED_MNIST = PermutedMNIST(
    batch_size=BATCH_SIZE,
    data_path="./data",
    train=True,
    download=False,
    seed=42,
    ptasks=PTASKS,
    downsample_size=DOWNSAMPLE_SIZE,
)


class TestMNISTPipeline(unittest.TestCase):
    def setUp(self):
        self.vanilla_mnist = get_vanilla_dataset(
            dset_name="mnist", download=False, downsample_size=DOWNSAMPLE_SIZE
        )
        return super().setUp()

    def test_downsample_transform(self):
        downsampled_pmnist_dloader_dict = PERMUTED_MNIST
        downsampled_smnist_dloader_dict = SPLIT_MNIST

        expected_downsample_size = (
            BATCH_SIZE,
            1,
            DOWNSAMPLE_SIZE,
            DOWNSAMPLE_SIZE,
        )

        smnist_dloader = downsampled_smnist_dloader_dict[0]
        for i, (imgs, labels) in enumerate(smnist_dloader):
            if i < len(smnist_dloader) - 1:
                self.assertEqual(
                    imgs.shape,
                    expected_downsample_size,
                )
                self.assertEqual(jnp.shape(labels), (BATCH_SIZE,))

        pmnist_dloader = downsampled_pmnist_dloader_dict[0]
        for i, (imgs, labels) in enumerate(pmnist_dloader):
            if i < len(pmnist_dloader) - 1:
                self.assertEqual(imgs.shape, expected_downsample_size)
                self.assertEqual(labels.shape, (BATCH_SIZE,))

    def test_dataloaders_dict(self):
        pmnist_dloader_dict = PERMUTED_MNIST
        smnist_dloader_dict = SPLIT_MNIST

        self.assertIsInstance(smnist_dloader_dict, dict)
        self.assertIsInstance(pmnist_dloader_dict, dict)
        self.assertEqual(len(pmnist_dloader_dict), PTASKS)
        self.assertEqual(len(smnist_dloader_dict), len(CLASSES_LIST))

        for i, dloader in pmnist_dloader_dict.items():
            self.assertIsInstance(dloader, DataLoader)
            self.assertIsInstance(i, int)
            self.assertIsInstance(dloader.dataset, Dataset)
            self.assertEqual(len(dloader.dataset), 60000)
            self.assertEqual(len(dloader), jnp.ceil(60000 / BATCH_SIZE))

        for i, dloader in smnist_dloader_dict.items():
            classes = CLASSES_LIST[i]

            label_mask = torch.isin(self.vanilla_mnist.targets, torch.tensor(classes))
            indices = torch.tensor([i for (i, x) in enumerate(label_mask) if x])

            self.assertIsInstance(dloader, DataLoader)
            self.assertIsInstance(i, int)
            self.assertIsInstance(dloader.dataset, Dataset)
            self.assertEqual(len(dloader.dataset), len(indices))
            self.assertEqual(len(dloader), jnp.ceil(len(indices) / BATCH_SIZE))

    def test_minmax(self):
        for ploader in PERMUTED_MNIST.values():
            for imgs, _ in ploader:
                self.assertGreaterEqual(jnp.min(imgs), 0.0)
                self.assertLessEqual(jnp.round(jnp.max(imgs), 6), 1.0)

        for sloader in SPLIT_MNIST.values():
            for imgs, _ in sloader:
                self.assertGreaterEqual(jnp.min(imgs), 0.0)
                self.assertLessEqual(jnp.round(jnp.max(imgs), 6), 1.0)

    def test_split_class_labels(self):
        zeros_and_ones = SPLIT_MNIST[0].dataset.indices
        twos_and_threes = SPLIT_MNIST[1].dataset.indices

        vanilla_mnist = get_vanilla_dataset(
            dset_name="mnist", download=False, downsample_size=14, train=True
        )

        zeros_and_ones = vanilla_mnist.targets[zeros_and_ones]
        twos_and_threes = vanilla_mnist.targets[twos_and_threes]

        for label in zeros_and_ones:
            if label.sum() == 0:
                self.assertTrue(torch.equal(label, torch.full_like(label, 0)))
            elif label.sum() == 1:
                self.assertTrue(torch.equal(label, torch.full_like(label, 1)))

            else:
                raise ValueError(
                    "Error: ground truth label in zeros and ones dataset is neither 0 or 1."
                )

        for label in twos_and_threes:
            if label.sum() == 2:
                self.assertTrue(torch.equal(label, torch.full_like(label, 2)))
            elif label.sum() == 3:
                self.assertTrue(torch.equal(label, torch.full_like(label, 3)))

            else:
                raise ValueError(
                    "Error: ground truth label in zeros and ones dataset is neither 0 or 1."
                )


if __name__ == "__main__":
    unittest.main()

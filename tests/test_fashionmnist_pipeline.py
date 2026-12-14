import unittest

import jax.numpy as jnp
import torch
from torch.utils.data import DataLoader, Dataset

from continax.benchmarks import *
from continax.benchmarks import get_vanilla_dataset

BATCH_SIZE = 256
CLASSES_LIST = [[0, 1], [2, 3]]
DOWNSAMPLE_SIZE = 14
SPLIT_FMNIST = SplitFMNIST(
    data_path="./data",
    download=False,
    train=True,
    batch_size=BATCH_SIZE,
    downsample_size=DOWNSAMPLE_SIZE,
    classes_list=CLASSES_LIST,
)


class TestFMNISTPipeline(unittest.TestCase):
    def setUp(self):
        self.vanilla_mnist = get_vanilla_dataset(
            dset_name="fmnist", download=False, downsample_size=DOWNSAMPLE_SIZE
        )
        return super().setUp()

    def test_downsample_transform(self):
        downsampled_fmnist_dloader_dict = SPLIT_FMNIST

        expected_downsample_size = (
            BATCH_SIZE,
            1,
            DOWNSAMPLE_SIZE,
            DOWNSAMPLE_SIZE,
        )

        fmnist_dloader = downsampled_fmnist_dloader_dict[0]
        for i, (imgs, labels) in enumerate(fmnist_dloader):
            if i < len(fmnist_dloader) - 1:
                self.assertEqual(
                    imgs.shape,
                    expected_downsample_size,
                )
                self.assertEqual(jnp.shape(labels), (BATCH_SIZE,))

    def test_dataloaders_dict(self):

        self.assertIsInstance(SPLIT_FMNIST, dict)
        self.assertEqual(len(SPLIT_FMNIST), len(CLASSES_LIST))

        for i, dloader in SPLIT_FMNIST.items():
            classes = CLASSES_LIST[i]

            label_mask = torch.isin(self.vanilla_mnist.targets, torch.tensor(classes))
            indices = torch.tensor([i for (i, x) in enumerate(label_mask) if x])

            self.assertIsInstance(dloader, DataLoader)
            self.assertIsInstance(i, int)
            self.assertIsInstance(dloader.dataset, Dataset)
            self.assertEqual(len(dloader.dataset), len(indices))
            self.assertEqual(len(dloader), jnp.ceil(len(indices) / BATCH_SIZE))

    def test_minmax(self):
        for dloader in SPLIT_FMNIST.values():
            for imgs, _ in dloader:
                self.assertGreaterEqual(jnp.min(imgs), 0.0)
                self.assertLessEqual(jnp.round(jnp.max(imgs), 6), 1.0)


if __name__ == "__main__":
    unittest.main()

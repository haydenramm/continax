import unittest

import jax.numpy as jnp
from torch.utils.data import DataLoader, Dataset

from continax.benchmarks import *

BATCH_SIZE = 256
DOWNSAMPLE_SIZE = 14
SPLIT_FMNIST = SplitFMNIST(
    data_path="./data",
    download=False,
    train=True,
    batch_size=BATCH_SIZE,
    downsample_size=DOWNSAMPLE_SIZE,
    classes_list=[[0, 1], [2, 3]],
)


class TestMNISTPipeline(unittest.TestCase):
    def setUp(self):

        return super().setUp()

    def test_downsample_transform(self):
        downsampled_fmnist_dloader_dict = SPLIT_FMNIST

        expected_downsample_size = (
            self.batch_size,
            1,
            self.downsample_size,
            self.downsample_size,
        )

        fmnist_dloader = downsampled_fmnist_dloader_dict[0]
        for i, (imgs, labels) in enumerate(fmnist_dloader):
            if i < len(fmnist_dloader) - 1:
                self.assertEqual(
                    imgs.shape,
                    expected_downsample_size,
                )
                self.assertEqual(jnp.shape(labels), (self.batch_size))

    def test_dataloaders_dict(self):

        classes_list = self.d["INDICES"]
        self.assertIsInstance(classes_list, list)

        sfmnist_dloader_dict = SPLIT_FMNIST

        self.assertIsInstance(sfmnist_dloader_dict, dict)
        self.assertEqual(len(sfmnist_dloader_dict), 5)

        for i, dloader in sfmnist_dloader_dict.items():
            classes = classes_list[i]

            label_mask = jnp.isin(self.vanilla_mnist.targets, jnp.array(classes))
            indices = jnp.array([i for (i, x) in enumerate(label_mask) if x])

            self.assertIsInstance(dloader, DataLoader)
            self.assertIsInstance(i, int)
            self.assertIsInstance(dloader.dataset, Dataset)
            self.assertEqual(len(dloader.dataset), len(indices))
            self.assertEqual(len(dloader), jnp.ceil(len(indices) / self.batch_size))

    def test_minmax(self):

        sfmnist_set = SPLIT_FMNIST
        for imgs, _ in DataLoader(sfmnist_set):
            self.assertGreaterEqual(jnp.min(imgs), 0.0)
            self.assertLessEqual(jnp.max(imgs), 1.0)


if __name__ == "__main__":
    unittest.main()

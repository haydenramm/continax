import json
import unittest

from continax.benchmarks.data_pipeline import *


class TestPipeline(unittest.TestCase):
    def setUp(self):

        with open("./config/configuration.json", "r") as f:
            self.d = json.load(f)

        self.vanilla_mnist = get_vanilla_mnist_dataset()
        self.batch_size = 256
        self.downsample_size = 14

        return super().setUp()

    def test_downsample_transform(self):
        downsampled_pmnist_dloader_dict = get_dataloader_dict(
            key="pmnist",
            ptasks=1,
            batch_size=self.batch_size,
            downsample_size=self.downsample_size,
        )

        downsampled_smnist_dloader_dict = get_dataloader_dict(
            key="smnist",
            classes_list=self.d["INDICES"],
            batch_size=self.batch_size,
            downsample_size=self.downsample_size,
        )

        expected_downsample_size = torch.Size(
            [self.batch_size, 1, self.downsample_size, self.downsample_size]
        )

        smnist_dloader = downsampled_smnist_dloader_dict[0]
        for i, (imgs, labels) in enumerate(smnist_dloader):
            if i < len(smnist_dloader) - 1:
                self.assertEqual(
                    imgs.shape,
                    expected_downsample_size,
                )
                self.assertEqual(
                    labels.shape,
                    torch.Size(
                        [self.batch_size],
                    ),
                )

        pmnist_dloader = downsampled_pmnist_dloader_dict[0]
        for i, (imgs, labels) in enumerate(pmnist_dloader):
            if i < len(pmnist_dloader) - 1:
                self.assertEqual(imgs.shape, expected_downsample_size)
                self.assertEqual(
                    labels.shape,
                    torch.Size(
                        [self.batch_size],
                    ),
                )

    def test_permute_transform(self):

        img = torch.randn((1, 28, 28))
        p_transform = PermuteTransform(seed=42)
        permuted_img = p_transform(img)

        self.assertEqual(img.shape, permuted_img.shape)
        self.assertTrue(torch.equal(img, p_transform.inverse_permutation(permuted_img)))

    def test_dataloaders_dict(self):
        pmnist_dloader_dict = get_dataloader_dict(
            key="pmnist", batch_size=self.batch_size, ptasks=3
        )

        classes_list = self.d["INDICES"]
        self.assertIsInstance(classes_list, list)

        smnist_dloader_dict = get_dataloader_dict(
            key="smnist", batch_size=self.batch_size, classes_list=classes_list
        )

        self.assertIsInstance(smnist_dloader_dict, dict)
        self.assertIsInstance(pmnist_dloader_dict, dict)
        self.assertEqual(len(pmnist_dloader_dict), 3)
        self.assertEqual(len(smnist_dloader_dict), 5)

        for i, dloader in pmnist_dloader_dict.items():
            self.assertIsInstance(dloader, DataLoader)
            self.assertIsInstance(i, int)
            self.assertIsInstance(dloader.dataset, Dataset)
            self.assertEqual(len(dloader.dataset), 60000)
            self.assertEqual(len(dloader), np.ceil(60000 / self.batch_size))

        for i, dloader in smnist_dloader_dict.items():
            classes = classes_list[i]

            label_mask = torch.isin(self.vanilla_mnist.targets, torch.tensor(classes))
            indices = torch.tensor([i for (i, x) in enumerate(label_mask) if x])

            self.assertIsInstance(dloader, DataLoader)
            self.assertIsInstance(i, int)
            self.assertIsInstance(dloader.dataset, Dataset)
            self.assertEqual(len(dloader.dataset), len(indices))
            self.assertEqual(len(dloader), np.ceil(len(indices) / self.batch_size))

    def test_minmax(self):

        permuted_set = get_permuted_mnist_dataset()
        downsampled_permuted_set = get_permuted_mnist_dataset(downsample_size=14)
        for (imgs, _), (imgs1, _), (imgs2, _) in zip(
            DataLoader(self.vanilla_mnist),
            DataLoader(permuted_set),
            DataLoader(downsampled_permuted_set),
        ):
            imgs_list = [imgs, imgs1, imgs2]
            for i in imgs_list:
                self.assertGreaterEqual(torch.min(i), 0.0)
                self.assertLessEqual(torch.max(i), 1.0)


class TestJaxConversion(unittest.TestCase):
    def test_jax_conversion(self):
        raise NotImplementedError


if __name__ == "__main__":
    unittest.main()

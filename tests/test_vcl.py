import json
import unittest

import torch

from turn_and_face_the_strange.algorithms import VCL
from turn_and_face_the_strange.models.mlp import MLP
from turn_and_face_the_strange.utils.data_pipeline import get_dataloader_dict


class TestVCL(unittest.TestCase):
    def setUp(self):

        with open("./config/configuration.json", "r") as f:
            self.d = json.load(f)

        self.batch_size = 256
        self.downsample_size = 14
        self.coreset_number = 200

        self.model = MLP(layer_sizes=self.d["LAYER_SIZES"])

        downsampled_pmnist_dloader_dict = get_dataloader_dict(
            key="pmnist", batch_size=self.batch_size, ptasks=3, downsample_size=14
        )
        self.vcl = VCL(
            model=self.model,
            dataloader_dict=downsampled_pmnist_dloader_dict,
            coreset_number=self.coreset_number,
        )
        return super().setUp()

    def test_initialization(self):
        """Tests initialization of the prior distribution with mean 0 and unit variance for each of the models."""

        # Ensure correct initialization of distributions with zero mean
        # and unit variance
        for mu in self.vcl.mus:
            self.assertTrue(torch.equal(mu, torch.zeros_like(mu)))
        for v in self.vcl.vs:
            self.assertTrue(torch.equal(v, torch.ones_like(v)))

        for mu, mu_c in zip(self.vcl.mus, self.vcl.mus_cached):
            self.assertTrue(torch.equal(mu, mu_c))
        for v, v_c in zip(self.vcl.vs, self.vcl.vs_cached):
            self.assertTrue(torch.equal(v, v_c))

    def test_coreset_updates(self):
        raise NotImplementedError

    def test_distribution_updates(self):
        raise NotImplementedError

    def test_data_prep(self):
        raise NotImplementedError


if __name__ == "__main__":
    unittest.main()

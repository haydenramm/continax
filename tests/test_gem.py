import unittest

from continax.algorithms import GEM
from continax.benchmarks.data_pipeline import get_dataloader_dict
from continax.models import MLP


class TestGem(unittest.TestCase):
    def setUp(self):
        self.model = MLP()
        dloader_dict = get_dataloader_dict(key="pmnist", batch_size=256, ptasks=2)
        self.gem = GEM(self.model, dloader_dict, memoryset_size=100)
        return super().setUp()

    def test_initialization(self):
        raise NotImplementedError

    def tearDown(self):
        return super().tearDown()


if __name__ == "__main__":
    unittest.main()

import unittest

from turn_and_face_the_strange.algorithms import GEM
from turn_and_face_the_strange.models import MLP
from turn_and_face_the_strange.utils.data_pipeline import get_dataloaders_dict


class TestGem(unittest.TestCase):
    def setUp(self):
        self.model = MLP()
        dloader_dict = get_dataloaders_dict(key="pmnist", batch_size=256, ptasks=2)
        self.gem = GEM(self.model, dloader_dict, memoryset_size=100)
        return super().setUp()

    def test_initialization(self):
        raise NotImplementedError

    def tearDown(self):
        return super().tearDown()


if __name__ == "__main__":
    unittest.main()

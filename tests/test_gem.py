import unittest

import optax

from continax.algorithms import GEM
from continax.benchmarks import SplitMNIST
from continax.models import LeNet5, LeNet5Cfg

DATALOADER_DICT = SplitMNIST(
    data_path="./data",
    train=True,
    download=False,
    downsample_size=14,
    classes_list=[[0, 1], [2, 3]],
    batch_size=256,
)


class TestEWC(unittest.TestCase):
    def setUp(self):
        cfg = LeNet5Cfg(img_size=14)
        self.model = LeNet5(cfg=cfg)
        self.opt = optax.adam(1e-3)
        self.dataloader_dict = DATALOADER_DICT
        return super().setUp()

    def run_ewc_loop(self):
        gem = GEM(self.model, self.dataloader_dict, self.opt, memoryset_size=10)
        model = gem.run_continual_learning_loop(1)
        self.assertIsInstance(model, LeNet5)

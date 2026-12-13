import unittest

import optax

from continax.algorithms import VCL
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
        vcl = VCL(
            self.model,
            self.dataloader_dict,
            self.opt,
            mc_sample_no=5,
            coreset_number=10,
        )
        (model_mus, model_sigmas) = vcl.run_continual_learning_loop(1)
        self.assertIsInstance(model_mus, LeNet5)
        self.assertIsInstance(model_sigmas, LeNet5)

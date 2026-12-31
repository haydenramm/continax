import faulthandler
import unittest

import equinox as eqx
import jax.random as jr
import optax
from torch.utils.data import DataLoader, Subset

from continax.algorithms import Joint
from continax.benchmarks import SplitMNIST, numpy_collate
from continax.models import *

faulthandler.dump_traceback_later(10, repeat=True)

DATALOADER_DICT = SplitMNIST(
    data_path="./data",
    train=True,
    download=False,
    downsample_size=14,
    classes_list=[[0, 1], [2, 3]],
    batch_size=256,
)


SMALL_DICT = {
    task: DataLoader(
        Subset(loader.dataset, range(8)),
        batch_size=4,
        collate_fn=numpy_collate,
    )
    for task, loader in DATALOADER_DICT.items()
}


def run_joint(testcase):
    joint = Joint(
        testcase.model,
        testcase.dataloader_dict,
        testcase.opt,
        model_state=testcase.model_state,
    )
    joint.run_continual_learning_loop(epochs=1)


class TestResNet18(unittest.TestCase):
    def setUp(self):
        cfg = ResNetCfg(img_size=14, layer_sizes=(8, 8, 8, 8, 8, 10))
        self.model, self.model_state = eqx.nn.make_with_state(ResNet18)(
            key=jr.key(0), cfg=cfg
        )
        self.opt = optax.adam(1e-3)
        self.dataloader_dict = SMALL_DICT
        return super().setUp()

    def test_setup(self):
        self.assertIsNotNone(self.model.cfg.layer_sizes)
        self.assertEqual(self.model.cfg.layer_sizes[-1], 10)

    def test_joint(self):
        run_joint(self)

"""
Unittests outline:
- Every model type needs to have:
    - No classes attribute
    - Layer sizes attribute

- Test every model on joint for single task

"""

import unittest

import jax.random as jr
import optax
from torch.utils.data import DataLoader, Subset

from continax.algorithms import GEM, LWF, VCL, VOGN, Joint, NaiveFinetune
from continax.benchmarks import SplitMNIST, numpy_collate
from continax.models import *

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


def run_gem(testcase):
    joint = GEM(testcase.model, testcase.dataloader_dict, testcase.opt)
    joint.run_continual_learning_loop(epochs=1)


def run_naive_finetune(testcase):
    joint = NaiveFinetune(testcase.model, testcase.dataloader_dict, testcase.opt)
    joint.run_continual_learning_loop(epochs=1)


def run_lwf(testcase):
    joint = LWF(testcase.model, testcase.dataloader_dict, testcase.opt)
    joint.run_continual_learning_loop(epochs=1)


def run_vcl(testcase):
    joint = VCL(testcase.model, testcase.dataloader_dict, testcase.opt)
    joint.run_continual_learning_loop(epochs=1)


def run_VOGN(testcase):
    joint = VOGN(testcase.model, testcase.dataloader_dict, testcase.opt)
    joint.run_continual_learning_loop(epochs=1)


class TestMLP(unittest.TestCase):
    def setUp(self):
        cfg = MLPCfg(layer_sizes=(14**2, 32, 32, 10))
        self.model = MLP(key=jr.key(0), cfg=cfg)
        self.opt = optax.adam(1e-3)
        self.dataloader_dict = SMALL_DICT
        self.model_state = None
        return super().setUp()

    def test_setup(self):
        self.assertIsNotNone(self.model.cfg.layer_sizes)
        self.assertEqual(self.model.cfg.layer_sizes[-1], 10)

    def test_joint(self):
        run_joint(self)


class TestLeNet5(unittest.TestCase):
    def setUp(self):
        cfg = LeNet5Cfg(img_size=14)
        self.model = LeNet5(key=jr.key(0), cfg=cfg)
        self.opt = optax.adam(1e-3)
        self.dataloader_dict = SMALL_DICT
        self.model_state = None
        return super().setUp()

    def test_setup(self):
        self.assertIsNotNone(self.model.cfg.layer_sizes)
        self.assertEqual(self.model.cfg.layer_sizes[-1], 10)

    def test_joint(self):
        run_joint(self)


class TestVit(unittest.TestCase):
    def setUp(self):
        cfg = ViTCfg(
            patch_size=2,
            no_patches=7**2,
            no_heads=1,
            no_blocks=1,
            embedding_dim=128,
            hidden_dim=128,
        )
        self.model = VisionTransformer(key=jr.key(0), cfg=cfg)
        self.opt = optax.adam(1e-3)
        self.dataloader_dict = SMALL_DICT
        self.model_state = None
        return super().setUp()

    def test_setup(self):
        self.assertIsNotNone(self.model.cfg.layer_sizes)
        self.assertEqual(self.model.cfg.layer_sizes[-1], 10)

    def test_joint(self):
        run_joint(self)


if __name__ == "__main__":
    unittest.main()

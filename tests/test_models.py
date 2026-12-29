"""
Unittests outline:
- Every model type needs to have:
    - No classes attribute
    - Layer sizes attribute

- Test every model on joint for single task

"""

import unittest

import equinox as eqx
import jax.random as jr
import optax

from continax.algorithms import GEM, LWF, VCL, VOGN, Joint, NaiveFinetune
from continax.benchmarks import SplitMNIST
from continax.models import *

DATALOADER_DICT = SplitMNIST(
    data_path="./data",
    train=True,
    download=False,
    downsample_size=14,
    classes_list=[[0, 1], [2, 3]],
    batch_size=256,
)


def run_joint(testcase):
    joint = Joint(testcase.model, testcase.dataloader_dict, testcase.opt)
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
        self.dataloader_dict = DATALOADER_DICT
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
        self.dataloader_dict = DATALOADER_DICT
        return super().setUp()

    def test_setup(self):
        self.assertIsNotNone(self.model.cfg.layer_sizes)
        self.assertEqual(self.model.cfg.layer_sizes[-1], 10)

    def test_joint(self):
        run_joint(self)


class TestDenseNet(unittest.TestCase):
    def setUp(self):
        cfg = DenseNetCfg()
        self.model = DenseNet(key=jr.key(0), cfg=cfg)
        self.opt = optax.adam(1e-3)
        self.dataloader_dict = DATALOADER_DICT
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
            no_layers=1,
            embedding_dim=128,
            hidden_dim=128,
        )
        self.model = VisionTransformer(key=jr.key(0), cfg=cfg)
        self.opt = optax.adam(1e-3)
        self.dataloader_dict = DATALOADER_DICT
        return super().setUp()

    def test_setup(self):
        self.assertIsNotNone(self.model.cfg.layer_sizes)
        self.assertEqual(self.model.cfg.layer_sizes[-1], 10)

    def test_joint(self):
        run_joint(self)


class TestResNet18(unittest.TestCase):
    def setUp(self):
        cfg = ResNetCfg()
        self.model, self.state = eqx.nn.make_with_state(ResNet18)(
            key=jr.key(0), cfg=cfg
        )
        self.opt = optax.adam(1e-3)
        self.dataloader_dict = DATALOADER_DICT
        return super().setUp()

    def test_setup(self):
        self.assertIsNotNone(self.model.cfg.layer_sizes)
        self.assertEqual(self.model.cfg.layer_sizes[-1], 10)

    def test_joint(self):
        run_joint(self)

    def test_gem(self):
        run_gem(self)

    def test_lwf(self):
        run_lwf(self)

    def test_vcl(self):
        run_vcl(self)

    def test_vogn(self):
        run_VOGN(self)

    def test_naive_finetune(self):
        run_naive_finetune(self)


if __name__ == "__main__":
    unittest.main()

import unittest

import jax.random as jr
import optax

from continax.algorithms import *
from continax.benchmarks import SplitCIFAR10
from continax.models import LeNet5, LeNet5Cfg

DATALOADER_DICT = SplitCIFAR10(
    data_path="./data",
    train=True,
    download=False,
    downsample_size=14,
    classes_list=[[0, 1], [2, 3]],
    batch_size=256,
)


class TestEWC(unittest.TestCase):
    def setUp(self):
        cfg = LeNet5Cfg(img_size=14, in_channels=3)
        self.model = LeNet5(key=jr.key(0), cfg=cfg)
        self.opt = optax.adam(1e-3)
        self.dataloader_dict = DATALOADER_DICT
        return super().setUp()

    def test_run_ewc_loop(self):
        ewc = EWC(self.model, self.dataloader_dict, self.opt, lam=1e2)
        model = ewc.run_continual_learning_loop(1)
        self.assertIsInstance(model, LeNet5)


class TestGEM(unittest.TestCase):
    def setUp(self):
        cfg = LeNet5Cfg(img_size=14, in_channels=3)
        self.model = LeNet5(key=jr.key(0), cfg=cfg)
        self.opt = optax.adam(1e-3)
        self.dataloader_dict = DATALOADER_DICT
        return super().setUp()

    def test_run_gem_loop(self):
        gem = GEM(self.model, self.dataloader_dict, self.opt, memoryset_size=10)
        model = gem.run_continual_learning_loop(1)
        self.assertIsInstance(model, LeNet5)


class TestLWF(unittest.TestCase):
    def setUp(self):
        cfg = LeNet5Cfg(img_size=14, in_channels=3)
        self.model = LeNet5(key=jr.key(0), cfg=cfg)
        self.opt = optax.adam(1e-3)
        self.dataloader_dict = DATALOADER_DICT
        return super().setUp()

    def test_run_lwf_loop(self):
        lwf = LWF(self.model, self.dataloader_dict, self.opt)
        model = lwf.run_continual_learning_loop(1)
        self.assertIsInstance(model, LeNet5)


class TestVCL(unittest.TestCase):
    def setUp(self):
        cfg = LeNet5Cfg(img_size=14, in_channels=3)
        self.model = LeNet5(key=jr.key(0), cfg=cfg)
        self.opt = optax.adam(1e-3)
        self.dataloader_dict = DATALOADER_DICT
        return super().setUp()

    def test_run_vcl_loop(self):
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


class TestVOGN(unittest.TestCase):
    def setUp(self):
        cfg = LeNet5Cfg(img_size=14, in_channels=3)
        self.model = LeNet5(key=jr.key(0), cfg=cfg)
        self.opt = optax.adam(1e-3)
        self.dataloader_dict = DATALOADER_DICT
        return super().setUp()

    def test_run_vogn_loop(self):
        cfg = VOGNCfg(alpha_schedule=1)
        vogn = VOGN(self.model, self.dataloader_dict, self.opt, cfg=cfg)
        (model_mus, model_sigmas) = vogn.run_continual_learning_loop(1)
        self.assertIsInstance(model_mus, LeNet5)
        self.assertIsInstance(model_sigmas, LeNet5)


class TestJoint(unittest.TestCase):
    def setUp(self):
        cfg = LeNet5Cfg(img_size=14)
        self.model = LeNet5(key=jr.key(0), cfg=cfg)
        self.opt = optax.adam(1e-3)
        self.dataloader_dict = DATALOADER_DICT
        return super().setUp()

    def test_run_joint_loop(self):
        joint = Joint(self.model, self.dataloader_dict, self.opt)
        (model_mus, model_sigmas) = joint.run_continual_learning_loop(1)
        self.assertIsInstance(model_mus, LeNet5)
        self.assertIsInstance(model_sigmas, LeNet5)


class TestNaiveFinetune(unittest.TestCase):
    def setUp(self):
        return super().setUp()

    def test_run_joint_loop(self):
        raise NotImplementedError

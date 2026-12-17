import unittest

import jax
import jax.numpy as jnp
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
CFG = LeNet5Cfg(img_size=14, in_channels=3)
OPT = optax.adam(1e-3)


class TestEWC(unittest.TestCase):
    def setUp(self):
        self.model = LeNet5(key=jr.key(0), cfg=CFG)
        return super().setUp()

    def test_run_ewc_loop(self):
        ewc = EWC(self.model, DATALOADER_DICT, OPT, lam=1e2)
        model = ewc.run_continual_learning_loop(1)
        self.assertIsInstance(model, LeNet5)


class TestGEM(unittest.TestCase):
    def setUp(self):
        self.model = LeNet5(key=jr.key(0), cfg=CFG)
        return super().setUp()

    def test_run_gem_loop(self):
        gem = GEM(self.model, DATALOADER_DICT, OPT, memoryset_size=10)
        model = gem.run_continual_learning_loop(1)
        self.assertIsInstance(model, LeNet5)


class TestLWF(unittest.TestCase):
    def setUp(self):
        self.model = LeNet5(key=jr.key(0), cfg=CFG)
        return super().setUp()

    def test_run_lwf_loop_no_warmup(self):
        cfg = LWFConfig(warmup_epochs=1)
        lwf = LWF(self.model, DATALOADER_DICT, OPT, cfg=cfg)
        (model, shared_params) = lwf.run_continual_learning_loop(1)
        self.assertIsInstance(model, LeNet5)
        self.assertIsInstance(shared_params, list)

    def test_run_lwf_loop_warmup(self):
        raise NotImplementedError
        cfg = LWFConfig(warmup_epochs=1)
        lwf = LWF(self.model, DATALOADER_DICT, OPT, cfg=cfg)
        (model, shared_params) = lwf.run_continual_learning_loop(2)
        self.assertIsInstance(model, LeNet5)
        self.assertIsInstance(shared_params, list)


class TestVCL(unittest.TestCase):
    def setUp(self):
        self.model = LeNet5(key=jr.key(0), cfg=CFG)
        return super().setUp()

    def test_run_vcl_loop(self):
        vcl = VCL(
            self.model,
            DATALOADER_DICT,
            OPT,
            mc_sample_no=5,
            coreset_number=10,
        )
        (model_mus, model_sigmas) = vcl.run_continual_learning_loop(1)
        self.assertIsInstance(model_mus, LeNet5)
        self.assertIsInstance(model_sigmas, LeNet5)

        flat_sigmas, _ = jax.flatten_util.ravel_pytree(model_sigmas)
        self.assertTrue(jnp.all(flat_sigmas[flat_sigmas > 0]))


class TestVOGN(unittest.TestCase):
    def setUp(self):
        self.model = LeNet5(key=jr.key(0), cfg=CFG)
        return super().setUp()

    def test_run_vogn_loop(self):
        cfg = VOGNCfg(alpha_schedule=1)
        vogn = VOGN(self.model, DATALOADER_DICT, OPT, vogn_cfg=cfg)
        (model_mus, model_sigmas) = vogn.run_continual_learning_loop(1)
        self.assertIsInstance(model_mus, LeNet5)
        self.assertIsInstance(model_sigmas, LeNet5)

        flat_sigmas, _ = jax.flatten_util.ravel_pytree(model_sigmas)
        self.assertTrue(jnp.all(flat_sigmas[flat_sigmas > 0]))


class TestJoint(unittest.TestCase):
    def setUp(self):
        self.model = LeNet5(key=jr.key(0), cfg=CFG)
        return super().setUp()

    def test_run_joint_loop(self):
        joint = Joint(self.model, DATALOADER_DICT, OPT)
        model = joint.run_continual_learning_loop(1)
        self.assertIsInstance(model, LeNet5)
        self.assertIsInstance(model, LeNet5)


class TestNaiveFinetune(unittest.TestCase):
    def setUp(self):
        self.model = LeNet5(key=jr.key(0), cfg=CFG)
        return super().setUp()

    def test_run_joint_loop(self):
        naive_finetune = NaiveFinetune(self.model, DATALOADER_DICT, OPT)
        model = naive_finetune.run_continual_learning_loop(1)
        self.assertIsInstance(model, LeNet5)
        self.assertIsInstance(model, LeNet5)

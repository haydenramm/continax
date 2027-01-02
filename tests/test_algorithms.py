import unittest

import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from torch.utils.data import DataLoader, Subset

from continax.algorithms import *
from continax.benchmarks import SplitCIFAR10, numpy_collate
from continax.models import LeNet5, LeNet5Cfg

DATALOADER_DICT = SplitCIFAR10(
    data_path="./data",
    train=True,
    download=True,
    downsample_size=14,
    classes_list=[[0, 1], [2, 3]],
    batch_size=256,
)
DATALOADER_DICT = {
    task: DataLoader(
        Subset(loader.dataset, range(8)),
        batch_size=4,
        collate_fn=numpy_collate,
    )
    for task, loader in DATALOADER_DICT.items()
}
CFG = LeNet5Cfg(img_size=14, in_channels=3)
OPT = optax.adam(1e-3)


class TestEWC(unittest.TestCase):
    def setUp(self):
        self.model = LeNet5(key=jr.key(0), cfg=CFG)
        return super().setUp()

    def test_run_ewc_loop(self):
        ewc = EWC(self.model, DATALOADER_DICT, OPT, lam=1e2)
        ewc.run_continual_learning_loop(1)
        model = ewc.get_model()
        self.assertIsInstance(model, LeNet5)

        stats = ewc.stats
        self.assertIsInstance(stats, dict)
        for task_stat in stats.values():
            self.assertIsInstance(task_stat["accs"], list)
            self.assertIsInstance(task_stat["losses"], list)

            self.assertEqual(len(task_stat["accs"]), 3)
            self.assertEqual(len(task_stat["accs"]), 3)


class TestGEM(unittest.TestCase):
    def setUp(self):
        self.model = LeNet5(key=jr.key(0), cfg=CFG)
        return super().setUp()

    def test_run_gem_loop(self):
        gem = GEM(self.model, DATALOADER_DICT, OPT, memoryset_size=10)
        gem.run_continual_learning_loop(1)
        model = gem.get_model()
        self.assertIsInstance(model, LeNet5)

        stats = gem.stats
        self.assertIsInstance(stats, dict)
        for task_stat in stats.values():
            self.assertIsInstance(task_stat["accs"], list)
            self.assertIsInstance(task_stat["losses"], list)

            self.assertEqual(len(task_stat["accs"]), 3)
            self.assertEqual(len(task_stat["accs"]), 3)


class TestLWF(unittest.TestCase):
    def setUp(self):
        self.model = LeNet5(key=jr.key(0), cfg=CFG)
        return super().setUp()

    def test_run_lwf_loop_warmup_only(self):
        cfg = LWFConfig(warmup_epochs=1)
        lwf = LWF(self.model, DATALOADER_DICT, OPT, cfg=cfg)
        lwf.run_continual_learning_loop(1)
        (model, shared_params) = lwf.get_model()
        self.assertIsInstance(model, LeNet5)
        self.assertIsInstance(shared_params, list)

    def test_run_lwf_loop(self):
        cfg = LWFConfig(warmup_epochs=1)
        lwf = LWF(self.model, DATALOADER_DICT, OPT, cfg=cfg)
        lwf.run_continual_learning_loop(2)
        (model, shared_params) = lwf.get_model()
        self.assertIsInstance(model, LeNet5)
        self.assertIsInstance(shared_params, list)

        stats = lwf.stats
        self.assertIsInstance(stats, dict)
        for task_stat in stats.values():
            self.assertIsInstance(task_stat["accs"], list)
            self.assertIsInstance(task_stat["losses"], list)

            self.assertEqual(len(task_stat["accs"]), 3)
            self.assertEqual(len(task_stat["accs"]), 3)


class TestVCL(unittest.TestCase):
    def setUp(self):
        self.model = LeNet5(key=jr.key(0), cfg=CFG)
        return super().setUp()

    def test_run_vcl_loop(self):
        vcl = VCL(
            self.model,
            DATALOADER_DICT,
            OPT,
        )
        vcl.run_continual_learning_loop(1)
        (model_mus, model_sigmas) = vcl.get_model()
        self.assertIsInstance(model_mus, LeNet5)
        self.assertIsInstance(model_sigmas, LeNet5)

        flat_sigmas, _ = jax.flatten_util.ravel_pytree(model_sigmas)
        self.assertTrue(jnp.all(flat_sigmas[flat_sigmas > 0]))

        stats = vcl.stats
        self.assertIsInstance(stats, dict)
        for task_stat in stats.values():
            self.assertIsInstance(task_stat["accs"], list)
            self.assertIsInstance(task_stat["losses"], list)

            self.assertEqual(len(task_stat["accs"]), 3)
            self.assertEqual(len(task_stat["accs"]), 3)


class TestVOGN(unittest.TestCase):
    def setUp(self):
        self.model = LeNet5(key=jr.key(0), cfg=CFG)
        return super().setUp()

    def test_run_vogn_loop(self):
        cfg = VOGNCfg(alpha_schedule=1)
        vogn = VOGN(self.model, DATALOADER_DICT, OPT, vogn_cfg=cfg)
        vogn.run_continual_learning_loop(1)
        (model_mus, model_sigmas) = vogn.get_model()
        self.assertIsInstance(model_mus, LeNet5)
        self.assertIsInstance(model_sigmas, LeNet5)

        flat_sigmas, _ = jax.flatten_util.ravel_pytree(model_sigmas)
        self.assertTrue(jnp.all(flat_sigmas[flat_sigmas > 0]))

        stats = vogn.stats
        self.assertIsInstance(stats, dict)
        for task_stat in stats.values():
            self.assertIsInstance(task_stat["accs"], list)
            self.assertIsInstance(task_stat["losses"], list)

            self.assertEqual(len(task_stat["accs"]), 3)
            self.assertEqual(len(task_stat["accs"]), 3)


class TestJoint(unittest.TestCase):
    def setUp(self):
        self.model = LeNet5(key=jr.key(0), cfg=CFG)
        return super().setUp()

    def test_run_joint_loop(self):
        joint = Joint(self.model, DATALOADER_DICT, OPT)
        joint.run_continual_learning_loop(1)
        model = joint.get_model()
        self.assertIsInstance(model, LeNet5)
        self.assertIsInstance(model, LeNet5)

        stats = joint.stats
        self.assertIsInstance(stats, dict)
        for task_stat in stats.values():
            self.assertIsInstance(task_stat["accs"], list)
            self.assertIsInstance(task_stat["losses"], list)

            self.assertEqual(len(task_stat["accs"]), 2)
            self.assertEqual(len(task_stat["accs"]), 2)

        combined_stats = joint.combined_stats
        self.assertEqual(len(combined_stats["accs"]), 2)
        self.assertEqual(len(combined_stats["losses"]), 2)


class TestNaiveFinetune(unittest.TestCase):
    def setUp(self):
        self.model = LeNet5(key=jr.key(0), cfg=CFG)
        return super().setUp()

    def test_run_joint_loop(self):
        naive_finetune = NaiveFinetune(self.model, DATALOADER_DICT, OPT)
        naive_finetune.run_continual_learning_loop(1)
        model = naive_finetune.get_model()
        self.assertIsInstance(model, LeNet5)
        self.assertIsInstance(model, LeNet5)

        stats = naive_finetune.stats
        self.assertIsInstance(stats, dict)
        for task_stat in stats.values():
            self.assertIsInstance(task_stat["accs"], list)
            self.assertIsInstance(task_stat["losses"], list)

            self.assertEqual(len(task_stat["accs"]), 3)
            self.assertEqual(len(task_stat["accs"]), 3)

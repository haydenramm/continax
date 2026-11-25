import unittest

import jax
import jax.numpy as jnp

from continax.models import *
from continax.models.config import CfgDict

"""
Unittests for running all models with a dummy dataset of a given size. This makes sure that a forwards
pass of each of the networks works.
"""


class TestLenet5(unittest.TestCase):
    """Tests the LeNet5 architecutre using dummy MNIST-shaped data."""

    def setUp(self):
        self.dummy_mnist_data = jax.random.normal(
            key=jax.random.key(0), shape=(10, 1, 28, 28)
        )
        return super().setUp()

    def test_bad_initialization(self):
        """Test that exceptions are raised when we don't provide an input configuration."""
        with self.assertRaises(ValueError):
            LeNet5()

    def test_forwards_pass(self):
        """Full test of lenet forwards pass, checking tensor shapes and data types."""
        lenet5_cfg = CfgDict({"in_channels": 784, "out_channels": 10})
        net = LeNet5(cfg=lenet5_cfg)
        logits = net(self.dummy_mnist_data)

        probabilities = jnp.exp(logits) / jnp.sum(jnp.exp(logits))

        # Test that the outs al
        self.assertEqual(self.dummy_mnist_data.shape[0], jnp.sum(probabilities))
        self.assertEqual((10, 10), logits.shape)
        self.assertIsInstance(logits, jax.Array)
        self.assertEqual(logits.dtype, jnp.float32)


class TestResnet18(unittest.TestCase):
    def test_bad_initialization(self):
        with self.assertRaises(ValueError):
            ResNet_18()

    def test_forwards_pass(self):
        raise NotImplementedError


class TestMLP(unittest.TestCase):
    def test_bad_initialization(self):
        with self.assertRaises(ValueError):
            ResNet_18()

    def test_forwards_pass(self):
        raise NotImplementedError


class TestViT(unittest.TestCase):
    def test_bad_initialization(self):
        with self.assertRaises(ValueError):
            ResNet_18()

    def test_forwards_pass(self):
        raise NotImplementedError


if __name__ == "__main__":
    unittest.main()

import unittest

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from continax.models import *

"""
Unittests for running all models with a dummy dataset of a given size. This makes sure that a forwards
pass of each of the networks works.
"""

N_SAMPLES = 5
dummy_mnist_data = jr.normal(key=jr.key(0), shape=(N_SAMPLES, 1, 28, 28))


class TestLenet5(unittest.TestCase):
    """Tests the LeNet5 architecutre using dummy MNIST-shaped data."""

    def test_bad_initialization(self):
        """Test that exceptions are raised when we don't provide an input configuration."""
        with self.assertRaises(ValueError):
            LeNet5(key=jr.key(0))

    def test_forwards_pass(self):
        """Full test of lenet forwards pass, checking tensor shapes and data types."""
        lenet5_cfg = {"in_channels": 1, "no_classes": 10, "img_size": 784}
        net = LeNet5(key=jr.key(0), cfg=lenet5_cfg)
        logits = jax.vmap(net, in_axes=0)(dummy_mnist_data)

        probabilities = jax.nn.softmax(logits, axis=1)

        # Test that the outs al
        self.assertAlmostEqual(dummy_mnist_data.shape[0], jnp.sum(probabilities))
        self.assertEqual((N_SAMPLES, 10), logits.shape)
        self.assertIsInstance(logits, jax.Array)
        self.assertEqual(logits.dtype, jnp.float32)


class TestResnet18(unittest.TestCase):
    def test_bad_initialization(self):
        with self.assertRaises(ValueError):
            ResNet_18(key=jr.key(0))

    def test_forwards_pass(self):
        cfg = {"img_size": 784, "in_channels": 1, "no_classes": 10}
        net, state = eqx.nn.make_with_state(ResNet_18)(key=jr.key(0), cfg=cfg)
        logits, state = jax.vmap(
            net, axis_name="batch", in_axes=(0, None), out_axes=(0, None)
        )(dummy_mnist_data, state)

        probabilities = jax.nn.softmax(logits, axis=1)
        self.assertAlmostEqual(dummy_mnist_data.shape[0], jnp.sum(probabilities))
        self.assertEqual((N_SAMPLES, 10), logits.shape)
        self.assertIsInstance(logits, jax.Array)
        self.assertEqual(logits.dtype, jnp.float32)


class TestMLP(unittest.TestCase):
    def test_forwards_pass(self):
        net = MLP(key=jr.key(0))
        logits = jax.vmap(net, in_axes=0)(dummy_mnist_data)

        probabilities = jax.nn.softmax(logits, axis=1)
        self.assertAlmostEqual(dummy_mnist_data.shape[0], jnp.sum(probabilities))
        self.assertEqual((N_SAMPLES, 10), logits.shape)
        self.assertIsInstance(logits, jax.Array)
        self.assertEqual(logits.dtype, jnp.float32)


class TestViT(unittest.TestCase):
    def test_forwards_pass(self):
        net = VisionTransformer(key=jr.key(0))
        logits = jax.vmap(net, in_axes=0)(dummy_mnist_data)

        probabilities = jax.nn.softmax(logits, axis=1)
        self.assertAlmostEqual(dummy_mnist_data.shape[0], jnp.sum(probabilities))
        self.assertEqual((N_SAMPLES, 10), logits.shape)
        self.assertIsInstance(logits, jax.Array)
        self.assertEqual(logits.dtype, jnp.float32)


if __name__ == "__main__":
    unittest.main()

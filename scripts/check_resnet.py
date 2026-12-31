import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from continax.models import ResNet18

model, state = eqx.nn.make_with_state(ResNet18)(jr.key(0))
print("built", flush=True)

x = jnp.ones((2, 1, 28, 28))
forward = jax.vmap(model, axis_name="batch", in_axes=(0, None), out_axes=(0, None))
out, state = forward(x, state)
jax.block_until_ready(out)
print("forward done", out.shape, flush=True)

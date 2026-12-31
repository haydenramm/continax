Machine learning frameworks should be (a) fast, (b) easy to write, and (c) fun to implement. Here with CONTINAX, we try to guarantee at least two of those three things.

CONTINAX is designed to fit into pre-existing JAX workflows. To get an idea of what this looks like, we use:
- **Equinox**, for building deep nets;
- **Optax**, for implementations of optimizer algorithms;
- **Lax et al.**, for low-level operations and loops in JAX.
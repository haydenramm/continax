import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import optax
from jax.flatten_util import ravel_pytree


def make_task(key, centre, rule, n=400):
    x = jax.random.normal(key, (n, 2)) * 0.8 + jnp.array(centre)
    return x, rule(x).astype(jnp.float32)


def plot_clusters(XA, XB):
    plt.scatter(XA[:, 0], XA[:, 1], color="b", label="Cluster 1")
    plt.scatter(XB[:, 0], XB[:, 1], color="r", label="Cluster 2")
    plt.legend()
    plt.title("Two tasks, clustered at two centres")
    plt.show()


# Generate keys and rules
kA, kB, kA2, kB2 = jax.random.split(jax.random.key(0), 4)
ruleA = lambda x: x[:, 1] > 0
ruleB = lambda x: x[:, 1] < 0

# two clusters areound (-2, 0) and (2, 9)
XA, yA = make_task(kA, (-2.0, 0.0), ruleA)
XB, yB = make_task(kB, (2.0, 0.0), ruleB)

print(yA)

XA_te, yA_te = make_task(kA2, (-2.0, 0.0), ruleA)
XB_te, yB_te = make_task(kB2, (2.0, 0.0), ruleB)


def init(key, sizes=(2, 32, 32, 1)):
    "Returns dictionary of parameters."
    ks = jax.random.split(key, len(sizes) - 1)
    return [
        {"w": jax.random.normal(k, (m, n)) / jnp.sqrt(m), "b": jnp.zeros(n)}
        for k, m, n in zip(ks, sizes[:-1], sizes[1:])
    ]


def logits_fn(params, x):
    """Forward pass fo network."""
    for l in params[:-1]:
        x = jnp.tanh(x @ l["w"] + l["b"])

    return (x @ params[-1]["w"] + params[-1]["b"])[..., 0]


def nll(params, X, y):
    """Cross entropy loss."""
    z = logits_fn(params, X)
    return jnp.mean(jnp.logaddexp(0.0, z) - y * z)


def acc(params, X, y):
    return jnp.mean((logits_fn(params, X) > 0) == (y > 0.5))


def train(params, X, y, steps=1500, penalty=None, lr=0.01):
    opt = optax.adam(lr)
    state = opt.init(params)

    def total(params):
        return nll(params, X, y) + (penalty(params) if penalty else 0.0)

    @jax.jit
    def step(params, state):
        g = jax.grad(total)(params)
        updates, state = opt.update(g, state)
        return optax.apply_updates(params, updates), state

    for _ in range(steps):
        params, state = step(params, state)

    return params


p0 = init(jax.random.key(3))
pA = train(p0, XA, yA, steps=300)
print(
    f"after task A:   acc A = {acc(pA, XA_te, yA_te):.2f}     acc B = {acc(pA, XB_te, yB_te):.2f}"
)

pB = train(pA, XB, yB, steps=3000)
print(
    f"Fine-tune on B: acc A = {acc(pB, XA_te, yA_te):.2f}     acc B = {acc(pB, XB_te, yB_te):.2f}"
)


def fisher_diag(params, X):
    def per_example_sq_grad(x):

        def logp(params, y):
            z = logits_fn(params, x[None])[0]
            return y * z - jnp.logaddexp(0.0, z)

        pr = jax.nn.sigmoid(logits_fn(params, x[None]))[0]
        g1 = jax.grad(logp)(params, 1.0)
        g0 = jax.grad(logp)(params, 0.0)
        return jax.tree.map(lambda a, b: pr * a**2 + (1 - pr) * b**2, g1, g0)

    sq = jax.vmap(per_example_sq_grad)(X)
    return jax.tree.map(lambda s: s.mean(0), sq)


def empirical_fisher_diag(params, X, Y):
    def per_example_sq_grad(x, y):

        def logp(params, y):
            z = logits_fn(params, x[None])[0]
            return y * z - jnp.logaddexp(0.0, z)

        pr = y
        g1 = jax.grad(logp)(params, 1.0)
        g0 = jax.grad(logp)(params, 0.0)
        return jax.tree.map(lambda a, b: pr * a**2 + (1 - pr) * b**2, g1, g0)

    sq = jax.vmap(per_example_sq_grad, in_axes=(0, 0))(X, Y)
    return jax.tree.map(lambda s: s.mean(0), sq)


F = fisher_diag(pA, XA)
flat_F, _ = ravel_pytree(F)
print("Fisher:    ", flat_F.shape, f" total mass {float(flat_F.sum()):.2f}")

# emp_F = empirical_fisher_diag(pA, XA, yA)
# flat_emp_F, _ = ravel_pytree(emp_F)
# print("Emp Fisher:", flat_emp_F.shape, f" total mass {float(flat_emp_F.sum()):.2f}")

# p_long = train(p0, XA, yA, steps=3000)
# print(
#     f"Total Fisher mass after 3000 steps: {float(ravel_pytree(fisher_diag(p_long, XA))[0].sum()):.4f}"
# )


def ewc_penalty(params, p_star, F, lam):
    sq = jax.tree.map(lambda a, b, f: jnp.sum(f * (a - b) ** 2), params, p_star, F)
    return 0.5 * lam * sum(jax.tree.leaves(sq))


print("   lambda    acc A    acc B")
for lam in [0.0, 1e4, 3e4, 4e4, 1e5]:
    pE = train(pA, XB, yB, steps=3000, penalty=lambda p: ewc_penalty(p, pA, F, lam))
    print(f"{lam:9.0f}    {acc(pE, XA_te, yA_te):.2f}     {acc(pE, XB_te, yB_te):.2f}")


N_REPLAY_SAMPLES = 20
XA_memory = jax.random.choice(key=jax.random.key(0), a=XA, shape=(N_REPLAY_SAMPLES,))
yA_memory = ruleA(XA_memory)
XB_augmented = jnp.concatenate([XB, XA_memory], axis=0)
yB_augmented = jnp.concatenate([yB, yA_memory], axis=0)
pR = train(pA, XB_augmented, yB_augmented, steps=3000)
print(
    f"Accuracy of replay with {N_REPLAY_SAMPLES} replay samples --- A: {acc(pR, XA_te, yA_te):.2f},  B: {acc(pR, XB_te, yB_te):.2f}"
)

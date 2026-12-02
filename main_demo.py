import jax.random as jr
import optax

import continax as ctx

LR = 1e-2

optimizer = optax.adam(LR)  # select optimizer
loss = optax.losses.safe_softmax_cross_entropy  # select loss criterion

# load model and specify hyperparameters
cfg = ctx.models.MLPCfg(layer_sizes=(14 * 14, 32, 32, 10))
km = jr.key(0)
model = ctx.models.MLP(key=km, cfg=cfg)

# Load dictionary of datasets
dataloader_dict = ctx.benchmarks.SplitMNIST(
    batch_size=256,
    classes_list=[[0, 1], [3, 4], [5, 6]],
    downsample_size=14,
    data_path="./data",
    train=True,
    download=False,
)
epochs_per_task = 5

algo = ctx.algorithms.EWC(
    model=model,
    optimizer=optimizer,
    dataloader_dict=dataloader_dict,
    lam=1e3,
)

model = algo.run_continual_learning_loop(epochs=epochs_per_task)
algo.display_stats()

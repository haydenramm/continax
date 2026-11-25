import jax
import optax
from optax.losses import safe_softmax_cross_entropy

import continax as ctx
from continax.models.config import AttrDict

LR = 1e-2

optimizer = optax.adam(LR)  # select optimizer
loss = safe_softmax_cross_entropy  # select loss criterion

km, kd = jax.random.split(jax.random.key(0))

# load model and specify hyperparameters

cfg = AttrDict({"in_chans": 1, "out_dims": 10})
model = ctx.models.LeNet5(key=km, cfg=cfg)

# Load dictionary of datasets
dataloaders_dict = ctx.utils.SplitMNIST(key=kd, tasks=[[0, 1], [3, 4], [5, 6]])
epochs_per_task = 10

algo = ctx.algorithms.VCL(
    model=model,
    optimizer=optimizer,
    dataloaders_dict=dataloaders_dict,
    epochs_per_task=10,
    loss=safe_softmax_cross_entropy,
)

model, loss_stats = algo.train()

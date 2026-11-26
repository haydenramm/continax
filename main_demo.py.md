# Demo of how things should roughly look

```bash
uv add continax
```

```python
import jax
import optax

import continax as ctx

LR = 1e-2

optimizer = optax.adam(LR)  # select optimizer
loss = optax.losses.safe_softmax_cross_entropy  # select loss criterion

km, kd = jax.random.split(jax.random.key(0))

# load model and specify hyperparameters

cfg = {"in_chans": 1, "out_dims": 10}
model = ctx.models.LeNet5(key=km, cfg=cfg)

# Load dictionary of datasets
dataloaders_dict = ctx.benchmarks.SplitMNIST(key=kd, tasks=[[0, 1], [3, 4], [5, 6]])
epochs_per_task = 10

algo = ctx.algorithms.VCL(
    model=model,
    optimizer=optimizer,
    dataloaders_dict=dataloaders_dict,
    epochs_per_task=epochs_per_task,
    loss=loss,
)

model, loss_stats = algo.train()
```

where `loss_stats' contains loss on all tasks as a function of epoch number (either a dictionary or a pd.DataFrame object).
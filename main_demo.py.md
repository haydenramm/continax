# Demo of how things should roughly look

```bash
uv add continax
```

```python
import jax
import continax as ctx
import optax
from ctx.models import LeNet5
from ctx.models.config import AttrDict
from ctx.utils.data import SplitMNIST
from ctx.algorithms import VCL
from optax.losses import safe_softmax_cross_entropy_loss

LR = 1e-2

optimizer = optax.adam(LR)  # select optimizer
loss = safe_softmax_cross_entropy_loss  # select loss criterion

km, kd = jax.random.split(jax.random.key(0))

# load model and specify hyperparameters
cfg = AttrDict({"in_chans": 1, "out_dims": 10})
model = LeNet5(key=km, cfg=cfg)

# Load dictionary of datasets
dataloaders_dict = SplitMNIST(key=kd, tasks=[[0, 1], [3, 4], [5, 6]])
epochs_per_task = 10

algo = VCL(
    model=model,
    optimizer=optimizer,
    dataloaders_dict=dataloaders_dict,
    epochs_per_task=10,
)

model, loss_stats = algo.train()
```

where `loss_stats' contains loss on all tasks as a function of epoch number (either a dictionary or a pd.DataFrame object).
<img src="./docs/continax_logo.png" style="width:200px" /><br/>
# CONTINAX
## Fast Continual Learning in Jax
This is the codebase for the paper "Turn and Face the Strange" by Ramm et al. (2026). 

```python
import jax.random as jr
import optax

import continax as ctx
from continax.algorithms import EWC, Joint, NaiveFinetune

LR = 1e-2

optimizer = optax.adam(LR)  # select optimizer

# load model and specify hyperparameters
cfg = ctx.models.MLPCfg(layer_sizes=(14 * 14, 32, 32, 10))
km = jr.key(0)

# Load dictionary of datasets
dataloader_dict = ctx.benchmarks.SplitMNIST(
    batch_size=256,
    classes_list=[[0, 1], [3, 4], [5, 6]],
    downsample_size=14,
    data_path="./data",
    train=True,
    download=False,
)
epochs_per_task = 5  # or epochs = [5, 5, 5]

# Elastic Weight Consolidation (EWC)
model = ctx.models.MLP(key=km, cfg=cfg)

ewc = EWC(
    model=model,
    optimizer=optimizer,
    dataloader_dict=dataloader_dict,
    lam=1e3,
)
model = ewc.run_continual_learning_loop(epochs=epochs_per_task)
ewc.display_stats()

# Naive Finetuning (EWC)
model = ctx.models.MLP(key=km, cfg=cfg)

nf = NaiveFinetune(model=model, optimizer=optimizer, dataloader_dict=dataloader_dict)
model = nf.run_continual_learning_loop(epochs=epochs_per_task)
nf.display_stats()

# Joint
model = ctx.models.MLP(key=km, cfg=cfg)

joint = Joint(model=model, optimizer=optimizer, dataloader_dict=dataloader_dict)
model = joint.run_continual_learning_loop(epochs=epochs_per_task)
nf.display_stats()
```
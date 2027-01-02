<img src="./docs/continax_logo.png" style="width:200px" /><br/>

# CONTINAX
**Please help us by starring / forking this repo and submitting bugs / suggestions via the issues tab. All contributions bring us closer to community adoption!**

## Fast Continual Learning in Jax
CONTINAX is a library for fast continual learning in JAX. It comes with fresh implementations of a number of popular continual learning algorithms, plus several common model architectures, all written in JAX and derivative libraries (Equinox, Optax). 

## Installation
TBD — pip install from PyPi.

## Documentation
Documentation is available at [https://haydenramm.github.io/continax/](https://haydenramm.github.io/continax/).

## Example usage
```python
# Available in library as main_demo.py
import jax.random as jr
import optax

import continax as ctx
from continax.algorithms import EWC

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
ewc.run_continual_learning_loop(epochs=epochs_per_task)
ewc.visualize_performance()

trained_model = ewc.get_model()
```

## Citation
If you used this library in the pursuit of academic work, please consider citing our arXiv preprint:
```bibtex

```

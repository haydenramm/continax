import optax
from torch.utils.data import DataLoader, Subset

from continax.algorithms import EWC
from continax.benchmarks.vision import SplitMNIST, numpy_collate
from continax.models import MLP, MLPCfg

DATALOADER_DICT = SplitMNIST(
    data_path="./data",
    train=True,
    download=True,
    downsample_size=14,
    classes_list=[[0, 1], [2, 3]],
    batch_size=256,
)


SMALL_DICT = {
    task: DataLoader(
        Subset(loader.dataset, range(8)),
        batch_size=4,
        collate_fn=numpy_collate,
    )
    for task, loader in DATALOADER_DICT.items()
}


def main():
    cfg = MLPCfg(layer_sizes=(14**2, 32, 32, 10))
    model = MLP(cfg=cfg)
    opt = optax.adam(1e-2)
    algo = EWC(model, SMALL_DICT, opt, lam=1e4)
    algo.run_continual_learning_loop(5)
    algo.visualize_performance(dset_name="SplitMNIST")


if __name__ == "__main__":
    main()

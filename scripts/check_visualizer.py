import optax

from continax.algorithms import EWC
from continax.benchmarks.vision import SplitMNIST
from continax.models import MLP, MLPCfg

DATALOADER_DICT = SplitMNIST(
    data_path="./data",
    train=True,
    download=True,
    downsample_size=14,
    classes_list=[[0, 1], [2, 3]],
    batch_size=256,
)


def main():
    cfg = MLPCfg(layer_sizes=(14**2, 32, 32, 10))
    model = MLP(cfg=cfg)
    opt = optax.adam(1e-2)
    algo = EWC(model, DATALOADER_DICT, opt, lam=1e1)
    algo.run_continual_learning_loop(5)
    algo.visualize_performance(
        dset_name="SplitMNIST", save_path="./docs/figures/ewc_performance.png"
    )


if __name__ == "__main__":
    main()

import json

import numpy as np
from torch.utils.data import DataLoader, Dataset

from turn_and_face_the_strange.algorithms.ewc import EWC
from turn_and_face_the_strange.models.net import MLP
from turn_and_face_the_strange.utils.data_pipeline import (
    get_permuted_mnist_dataset,
    get_split_mnist_dataset,
    get_vanilla_mnist_dataset,
)


def load_configuration(config_path="./config") -> dict:
    """Loads hyperparameters from JSON file."""
    d = json.load(fp=config_path)
    return d


def run_ewc(vanilla_mnist: Dataset, d: dict):
    """Runs EWC training regimen for split + permuted MNIST.

    @param vanilla_mnist: Raw MNIST training set without splitting / permutations.
    @param d: Dictionary of configuration information.
    """
    mnist_split_dataloaders = [
        DataLoader(get_split_mnist_dataset(mnist_dataset=vanilla_mnist, indices=idxs))
        for idxs in d["INDICES"]
    ]

    min_seed = 41
    max_seed = 47
    permutation_seeds = np.arange(min_seed, max_seed, step=1)
    mnist_permuted_dataloaders = [
        DataLoader(get_permuted_mnist_dataset(seed=ps)) for ps in permutation_seeds
    ]

    my_model = MLP(layer_sizes=d["LAYER_SIZES"], activation_key="relu")

    ewc_split_MNIST = EWC(
        model=my_model, dataloaders=mnist_split_dataloaders, lamda=d["LAMDA"]
    )
    ewc_split_MNIST.run_continual_learning_loop(epochs_per_task=d["EPOCHS_PER_TASK"])

    ewc_permuted_MNIST = EWC(model=my_model, dataloaders=mnist_permuted_dataloaders)
    ewc_permuted_MNIST.run_continual_learning_loop(epochs_per_task=d["EPOCHS_PER_TASK"])


def run_vogn(d):
    raise NotImplementedError


def run_vcl(d):
    raise NotImplementedError


def main(data_path="./data"):
    vanilla_mnist = get_vanilla_mnist_dataset(data_path=data_path)
    d = load_configuration()
    run_ewc(vanilla_mnist=vanilla_mnist, d=d)


if __name__ == "__main__":
    main()

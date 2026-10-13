import numpy as np
from torch.utils.data import DataLoader, Dataset

from turn_and_face_the_strange.algorithms.ewc import EWC
from turn_and_face_the_strange.models.net import MLP
from turn_and_face_the_strange.utils.data_pipeline import (
    get_permuted_mnist_dataset,
    get_split_mnist_dataset,
    get_vanilla_mnist_dataset,
)

EPOCHS_PER_TASK = 10
LAMDA = 1


def run_ewc(vanilla_mnist: Dataset):
    indices = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
    mnist_split_dataloaders = [
        DataLoader(get_split_mnist_dataset(mnist_dataset=vanilla_mnist, indices=idxs))
        for idxs in indices
    ]

    permutation_seeds = np.arange(41, 47, step=1)
    mnist_permuted_dataloaders = [
        DataLoader(get_permuted_mnist_dataset(seed=ps)) for ps in permutation_seeds
    ]

    my_model = MLP(layer_sizes=[784, 512, 512, 10], activation_key="relu")

    ewc_split_MNIST = EWC(
        model=my_model, dataloaders=mnist_split_dataloaders, lamda=LAMDA
    )
    ewc_split_MNIST.run_continual_learning_loop(epochs_per_task=EPOCHS_PER_TASK)

    ewc_permuted_MNIST = EWC(model=my_model, dataloaders=mnist_permuted_dataloaders)
    ewc_permuted_MNIST.run_continual_learning_loop(epochs_per_task=EPOCHS_PER_TASK)


def run_vogn():
    raise NotImplementedError


def run_vcl():
    raise NotImplementedError


def main():
    data_path = "./data"
    vanilla_mnist = get_vanilla_mnist_dataset(data_path=data_path)
    run_ewc(vanilla_mnist=vanilla_mnist)


if __name__ == "__main__":
    main()

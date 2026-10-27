"""
Data preprocessing pipeline for MNIST. Here, we create methods for building Permuted and Split MNIST datasets from scratch.
I have tried to use as much of the existing PyTorch infrastructure as possible.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import MNIST

# Make sure that everything is purely deterministic
torch.use_deterministic_algorithms(True)


class PermuteTransform:
    """Custom transform which permutes MNIST.

    @param img:  Input image, not permuted
    @return img: Image after permutation applied

    """

    def __init__(self, seed: int):
        self.seed = seed

    def __call__(self, sample: torch.Tensor) -> torch.Tensor:
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        permutation = torch.randperm(n=28 * 28, generator=generator)
        sample = sample.view(
            -1,
        )[permutation]
        sample = sample.view(-1, 28, 28)
        return sample


######################################
# Utilities for visualizing the data #
######################################


# ---------------------------- #
def visualize_dataset(
    dataset: Dataset | Subset, dataset_name: str | None = None, sample_seed: int = 42
) -> None:
    """Plots 9 samples from a dataset as bitmap images.

    @param dataset:      The dataset whose samples we want to visualize.
    @param dataset_name: String label denoting the name of the dataset.
    """

    fig = plt.figure(figsize=(8, 8))
    cols, rows = 3, 3
    generator = torch.Generator()
    generator.manual_seed(sample_seed)
    for i in range(1, cols * rows + 1):
        sample_idx = torch.randint(len(dataset), size=(1,), generator=generator).item()
        img, label = dataset[sample_idx]
        fig.add_subplot(rows, cols, i)
        plt.imshow(img.squeeze(), cmap="gray")
        plt.title(label=label)
    fig.suptitle(dataset_name)
    plt.show()


# ---------------------------- #
def visualize_permutation(seed: int = 42) -> None:
    permute_transform = PermuteTransform(seed=seed)
    img = torch.randn(size=(1, 28, 28))
    img_permuted = permute_transform(img)

    _, axs = plt.subplots(figsize=(8, 4), nrows=1, ncols=2)
    axs[0].imshow(img.detach().numpy()[0])
    axs[0].set_title("Original image tensor")
    axs[1].imshow(img_permuted.detach().numpy()[0])
    axs[1].set_title("Permuted image tensor")
    plt.show()


# ---------------------------- #
def visualize_pipeline() -> None:
    """Function for sanity-checking the permutations."""

    vanilla_train_set = get_vanilla_mnist_dataset()
    permuted_train_set = get_permuted_mnist_dataset()
    permuted_train_set_1 = get_permuted_mnist_dataset(seed=43)
    zeros_ones_train_set = get_split_mnist_dataset(
        mnist_dataset=vanilla_train_set, indices=[0, 1]
    )
    ones_threes_train_set = get_split_mnist_dataset(
        mnist_dataset=vanilla_train_set, indices=[1, 3]
    )

    visualize_permutation()
    visualize_dataset(dataset=vanilla_train_set, dataset_name="MNIST")
    visualize_dataset(dataset=permuted_train_set, dataset_name="Permuted MNIST")
    visualize_dataset(dataset=permuted_train_set_1, dataset_name="Permuted MNIST 1")
    visualize_dataset(dataset=zeros_ones_train_set, dataset_name="Split MNIST [0, 1]")
    visualize_dataset(dataset=ones_threes_train_set, dataset_name="Split MNIST [1, 3]")


# ---------------------------- #
def inspect_split_loader():
    """Function to make sure that all of the indices in the split loader are correct."""
    vanilla_train_set = get_vanilla_mnist_dataset()
    split_train_set = get_split_mnist_dataset(
        mnist_dataset=vanilla_train_set, indices=[0, 1]
    )
    split_loader = DataLoader(split_train_set)
    for i, (_, targets) in enumerate(split_loader):
        if i < 20:
            assert targets.item() == 0 or targets.item() == 1


#####################
# Dataset retrieval #
#####################


# ---------------------------- #
def get_vanilla_mnist_dataset(
    data_path: str | os.PathLike = "../data", train: bool = True
) -> Dataset:

    vanilla_train_set = MNIST(
        root=data_path,
        train=train,
        download=True,
        transform=torchvision.transforms.ToTensor(),
    )

    return vanilla_train_set


# ---------------------------- #
def get_permuted_mnist_dataset(
    data_path: str | os.PathLike = "../data", train: bool = True, seed: int = 42
) -> Dataset:

    permuted_dataset = MNIST(
        root=data_path,
        train=train,
        download=True,
        transform=torchvision.transforms.Compose(
            [torchvision.transforms.ToTensor(), PermuteTransform(seed=seed)]
        ),
    )

    return permuted_dataset


# ---------------------------- #
def get_split_mnist_dataset(mnist_dataset: Dataset, indices: list[int]) -> Dataset:
    """Extracts digit class(es) from MNIST as a subset."""
    label_mask = torch.isin(mnist_dataset.targets, torch.tensor(indices))
    indices = torch.tensor([i for (i, x) in enumerate(label_mask) if x])
    class_data = Subset(dataset=mnist_dataset, indices=indices)
    return class_data


# ---------------------------- #
def get_dataloaders_list(
    key, *, data_path="./data", indices, seed, ptasks
) -> list[DataLoader]:
    if key == "pmnist":
        if ptasks is None:
            raise ValueError(
                "Error: have not specified the number of permutated MNIST tasks we want to run."
            )
        min_seed = seed
        max_seed = seed + (ptasks - 1)
        permutation_seeds = np.arange(min_seed, max_seed, step=1)
        dataloaders = [
            DataLoader(get_permuted_mnist_dataset(seed=ps)) for ps in permutation_seeds
        ]

    elif key == "smnist":
        vanilla_mnist_dataset = get_vanilla_mnist_dataset(data_path)
        dataloaders = [
            DataLoader(
                get_split_mnist_dataset(
                    mnist_dataset=vanilla_mnist_dataset, indices=idxs
                )
            )
            for idxs in indices
        ]

    else:
        raise ValueError(f"Unknown key for dataset selection: {key}.")

    return dataloaders


# ---------------------------- #
def main():
    visualize_pipeline()
    inspect_split_loader()


if __name__ == "__main__":
    main()

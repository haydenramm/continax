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


class PermuteTransform:
    """Custom transform which permutes MNIST.

    @param img:  Input image, not permuted
    @return img: Image after permutation applied

    """

    def __init__(self, *, img_size: int = 28, seed: int = 42):
        """
        Initialization function for the Permutation Transform. Performs a fixed
        pseudorandom permutation on all images in a dataset, seeded.

        @param img_size: Size of the image tensor. Defaults to 28 (MNIST)
        @param seed:     Pseudorandom seed value for the permutation.
        """
        self.seed = seed
        generator = torch.Generator()
        generator.manual_seed(int(self.seed))
        self.permutation = torch.randperm(n=img_size * img_size, generator=generator)

        self.img_size = img_size

    def __call__(self, sample: torch.Tensor) -> torch.Tensor:
        """Performs permutation on a sample.

        @param sample:  Image tensor object drawn from the dataset.
        @return sample: Permuted image tensor.
        """

        sample = sample.view(
            -1,
        )[self.permutation]
        sample = sample.view(-1, self.img_size, self.img_size)
        return sample

    def inverse_permutation(self, permuted_image):
        inv = torch.empty_like(self.permutation)
        inv[self.permutation] = torch.arange(
            self.permutation.size(0), device=self.permutation.device
        )
        img = permuted_image.view(-1)[inv]
        img = img.view(-1, self.img_size, self.img_size)
        return img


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
    @param sample_seed:  Seed for pseudorandom sampling of images from the dataset.
    """

    fig = plt.figure(figsize=(8, 8))
    cols, rows = 3, 3
    generator = torch.Generator()
    generator.manual_seed(sample_seed)

    # Plot nine randomly selected images.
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
    """Visualizes the permutation by plotting the permuted image.

    @param seed: Seed for pseudorandom permutation of the image.
    """

    permute_transform = PermuteTransform(img_size=28, seed=seed)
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
    zeros_ones_train_set = get_split_mnist_dataset(indices=[0, 1])
    ones_threes_train_set = get_split_mnist_dataset(indices=[1, 3])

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
    data_path: str | os.PathLike = "./data",
    *,
    train: bool = True,
    downsample_size: int | None = None,
) -> Dataset:
    """Return the normal "vanilla" MNIST dataset, where the images have only been transformed into tensors.

    @param data_path:        Path at which the MNIST dataset will be stored.
    @param train:            Boolean variable. If set to true, then the train dataset is downloaded. Else, the validation set.
    @return vanilla_dataset: Dataset object containing either the MNIST train or validation set.
    """

    transform = torchvision.transforms.ToTensor()
    if downsample_size is not None:
        transform = torchvision.transforms.Compose(
            [
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Resize((downsample_size, downsample_size)),
            ]
        )

    vanilla_dataset = MNIST(
        root=data_path,
        train=train,
        download=True,
        transform=transform,
    )
    assert len(vanilla_dataset) == 60000

    return vanilla_dataset


# ---------------------------- #
def get_permuted_mnist_dataset(
    data_path: str | os.PathLike = "./data",
    *,
    train: bool = True,
    seed: int = 42,
    downsample_size: int | None = None,
) -> Dataset:
    """Returns a permuted copy of the MNIST dataset, where the random permutation is governed by the seed supplied.

    @param data_path:        Path at which the MNIST dataset will be stored.
    @param train:            Boolean variable. If set to true, then the train dataset is downloaded. Else, the validation set.
    @param seed:             Seed for pseudorandom permutation of the image.
    @return vanilla_dataset: Dataset object containing either the MNIST train or validation set.
    """

    transform = torchvision.transforms.Compose(
        [torchvision.transforms.ToTensor(), PermuteTransform(seed=seed)]
    )
    if downsample_size is not None:
        transform = torchvision.transforms.Compose(
            [
                torchvision.transforms.Resize((downsample_size, downsample_size)),
                torchvision.transforms.ToTensor(),
                PermuteTransform(img_size=downsample_size, seed=seed),
            ]
        )

    permuted_dataset = MNIST(
        root=data_path, train=train, download=True, transform=transform
    )

    # assert len(permuted_dataset) == 60000

    return permuted_dataset


# ---------------------------- #
def get_split_mnist_dataset(
    data_path: str | os.PathLike = "./data",
    *,
    train: bool = True,
    classes: list[int],
    downsample_size: int | None = None,
) -> Dataset:
    """Extracts digits from specified classes from MNIST as a subset.

    @param mnist_dataset:   The vanilla MNIST dataset from which we want to extract digits of specific classes.
    @param classes:         List of integers specifying which digit classes we want to extract from MNIST.
    @return classes_subset: Subset object containing digits from the specified class.
    """

    transform = torchvision.transforms.ToTensor()
    if downsample_size is not None:
        transform = torchvision.transforms.Compose(
            [
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Resize((downsample_size, downsample_size)),
            ]
        )

    mnist_dataset = MNIST(
        root=data_path,
        train=train,
        download=True,
        transform=transform,
    )
    label_mask = torch.isin(mnist_dataset.targets, torch.tensor(classes))
    indices = torch.tensor([i for (i, x) in enumerate(label_mask) if x])
    classes_subset = Subset(dataset=mnist_dataset, indices=indices)
    return classes_subset


# ---------------------------- #
def get_dataloader_dict(
    key,
    *,
    batch_size: int,
    data_path="./data",
    classes_list: list[list[int]] | None = None,
    seed: int = 42,
    ptasks: int | None = None,
    downsample_size: int | None = None,
) -> dict[DataLoader]:
    """Produces a dictionary of dataloaders, which each dataloader corresponding to a separate task in the CL regime.

    @param key:             Specifies which dataset (permuted or split MNIST) we are interested in.
    @param batch_size:      Size of the SGD batch for the DataLoader object.
    @param data_path:       Path where the data will be stored.
    @param classes_list:    For permuted MNIST, this is a list of list of integers. Each item in the list
                            is a list of class labels that will appear in a specific task.
    @param seed:            Seed for generating random permutations of the MNIST set, if pmnist is selected.
    @param ptasks:          Number of permutation tasks if the user requests the permutation dataset.
    @param downsample_size: Post-downsizing image dimension of mnist.
    """

    vanilla_mnist_dataset = get_vanilla_mnist_dataset(
        data_path, downsample_size=downsample_size
    )

    if key == "pmnist":
        if ptasks is None:
            raise ValueError(
                "Error: have not specified the number of permutated MNIST tasks we want to run."
            )
        if seed is None:
            raise ValueError("No random seed provided for permutation.")

        min_seed = seed
        max_seed = seed + (ptasks - 1)  # One task should be the unpermuted vanilla set.
        permutation_seeds = np.arange(min_seed, max_seed, step=1)
        dataloaders_list = [
            DataLoader(
                dataset=get_permuted_mnist_dataset(
                    seed=ps, downsample_size=downsample_size
                ),
                batch_size=batch_size,
                shuffle=True,
            )
            for ps in permutation_seeds
        ]
        dataloaders_list.append(
            DataLoader(vanilla_mnist_dataset, batch_size=batch_size, shuffle=True)
        )

    elif key == "smnist":
        dataloaders_list = [
            DataLoader(
                get_split_mnist_dataset(
                    classes=classes,
                    downsample_size=downsample_size,
                ),
                batch_size=batch_size,
                shuffle=True,
            )
            for classes in classes_list
        ]

    else:
        raise ValueError(f"Unknown key for dataset selection: {key}.")

    dataloaders_dict = {i: dataloader for i, dataloader in enumerate(dataloaders_list)}

    return dataloaders_dict


class SplitMNIST:
    def __init__(self):
        pass

    def __new__(cls):
        return get_dataloader_dict()


class PermutedMNIST:
    def __init__(self):
        pass

    def __new__(cls):
        return get_dataloader_dict()


# ---------------------------- #
def main():
    visualize_pipeline()
    inspect_split_loader()


if __name__ == "__main__":
    main()

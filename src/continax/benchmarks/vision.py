"""
Data preprocessing pipeline for MNIST. Here, we create methods for building Permuted and Split MNIST datasets from scratch.
I have tried to use as much of the existing PyTorch infrastructure as possible.
"""

import os

import jax.numpy as jnp
import numpy as np
import torch
import torchvision
from jax.tree_util import tree_map
from torch.utils.data import DataLoader, Dataset, Subset, default_collate
from torchvision.datasets import CIFAR10, CIFAR100, MNIST, FashionMNIST

from continax.transforms import PermuteTransform

DATASET_MAPPING = {
    "mnist": MNIST,
    "cifar10": CIFAR10,
    "cifar100": CIFAR100,
    "fmnist": FashionMNIST,
}

DATASET_SIZE_MAPPING = {
    "mnist": (1, 28, 28),
    "cifar10": (3, 32, 32),
    "cifar100": (3, 32, 32),
    "fmnist": (1, 28, 28),
}

DATASET_CLASSES_MAPPING = {
    "mnist": 10,
    "cifar10": 10,
    "cifar100": 100,
    "fmnist": 10,
}

__all__ = [
    "PermutedCIFAR10",
    "PermutedCIFAR100",
    "PermutedMNIST",
    "SplitCIFAR10",
    "SplitCIFAR100",
    "SplitFMNIST",
    "SplitMNIST",
    "get_vanilla_dataset",
    "numpy_collate",
]


def numpy_collate(batch):
    return tree_map(np.asarray, default_collate(batch))


def cast(pic):
    return np.array(pic, dtype=jnp.float32)


#####################
# Dataset retrieval #
#####################


# ---------------------------- #
def get_vanilla_dataset(
    dset_name: str,
    data_path: str | os.PathLike = "./data",
    *,
    train: bool = True,
    download: bool = True,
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
                cast,
            ]
        )

    vanilla_dataset = DATASET_MAPPING[dset_name](
        root=data_path,
        train=train,
        download=download,
        transform=transform,
    )

    return vanilla_dataset


# ---------------------------- #
def get_permuted_dataset(
    dset_name: str,
    data_path: str | os.PathLike = "./data",
    *,
    train: bool = True,
    download: bool = True,
    seed: int = 42,
    downsample_size: int | None = None,
) -> Dataset:
    """Returns a permuted copy of the MNIST dataset, where the random permutation is governed by the seed supplied.

    @param data_path:        Path at which the MNIST dataset will be stored.
    @param train:            Boolean variable. If set to true, then the train dataset is downloaded. Else, the validation set.
    @param seed:             Seed for pseudorandom permutation of the image.
    @return vanilla_dataset: Dataset object containing either the MNIST train or validation set.
    """

    if downsample_size is not None:
        img_chans = DATASET_SIZE_MAPPING[dset_name][0]
        transform = torchvision.transforms.Compose(
            [
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Resize((downsample_size, downsample_size)),
                PermuteTransform(
                    img_size=downsample_size, img_chans=img_chans, seed=seed
                ),
                cast,
            ]
        )
    else:
        img_size = DATASET_SIZE_MAPPING[dset_name][1]
        transform = torchvision.transforms.Compose(
            [
                torchvision.transforms.ToTensor(),
                PermuteTransform(img_size=img_size, seed=seed),
                cast,
            ]
        )

    permuted_dataset = DATASET_MAPPING[dset_name](
        root=data_path, train=train, download=download, transform=transform
    )

    return permuted_dataset


# ---------------------------- #
def get_split_dataset(
    dset_name: str,
    data_path: str | os.PathLike = "./data",
    *,
    train: bool = True,
    download: bool = True,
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
                cast,
            ]
        )

    dataset = DATASET_MAPPING[dset_name](
        root=data_path,
        train=train,
        download=download,
        transform=transform,
    )
    targets = (
        dataset.targets
        if isinstance(dataset.targets, torch.Tensor)
        else torch.tensor(dataset.targets)
    )
    label_mask = torch.isin(targets, torch.tensor(classes))
    indices = torch.tensor([i for (i, x) in enumerate(label_mask) if x])
    classes_subset = Subset(dataset=dataset, indices=indices)
    return classes_subset


# ---------------------------- #
def get_split_dataloader_dict(
    dset_name,
    *,
    batch_size: int,
    data_path: str | os.PathLike,
    train: bool = True,
    download: bool = True,
    classes_list: list[list[int]] | None = None,
    downsample_size: int | None = None,
) -> dict[DataLoader]:
    """Produces a dictionary of dataloaders, which each dataloader corresponding to a separate task in the CL regime.

    @param dset_name:             Specifies which dataset (permuted or split MNIST) we are interested in.
    @param batch_size:      Size of the SGD batch for the DataLoader object.
    @param data_path:       Path where the data will be stored.
    @param classes_list:    For permuted MNIST, this is a list of list of integers. Each item in the list
                            is a list of class labels that will appear in a specific task.
    @param seed:            Seed for generating random permutations of the MNIST set, if pmnist is selected.
    @param ptasks:          Number of permutation tasks if the user requests the permutation dataset.
    @param downsample_size: Post-downsizing image dimension of mnist.
    """

    dataloaders_list = [
        DataLoader(
            get_split_dataset(
                dset_name,
                data_path=data_path,
                classes=classes,
                train=train,
                download=download,
                downsample_size=downsample_size,
            ),
            batch_size=batch_size,
            shuffle=not train,
            collate_fn=numpy_collate,
        )
        for classes in classes_list
    ]

    dataloaders_dict = {i: dataloader for i, dataloader in enumerate(dataloaders_list)}

    return dataloaders_dict


def get_permuted_dataloader_dict(
    dset_name,
    *,
    batch_size: int,
    data_path: str | os.PathLike,
    train: bool = True,
    download: bool = True,
    seed: int = 42,
    ptasks: int | None = None,
    downsample_size: int | None = None,
) -> dict[DataLoader]:
    """Produces a dictionary of dataloaders, which each dataloader corresponding to a separate task in the CL regime."""

    vanilla_dataset = get_vanilla_dataset(
        dset_name, data_path, downsample_size=downsample_size
    )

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
            dataset=get_permuted_dataset(
                dset_name,
                data_path=data_path,
                train=train,
                download=download,
                seed=ps,
                downsample_size=downsample_size,
            ),
            batch_size=batch_size,
            shuffle=True,
            collate_fn=numpy_collate,
        )
        for ps in permutation_seeds
    ]
    dataloaders_list.append(
        DataLoader(
            vanilla_dataset,
            batch_size=batch_size,
            collate_fn=numpy_collate,
            shuffle=True,
        )
    )

    dataloaders_dict = {i: dataloader for i, dataloader in enumerate(dataloaders_list)}

    return dataloaders_dict


class SplitSet:
    dset_name: str

    def __new__(
        cls,
        *,
        batch_size: int,
        data_path: str | os.PathLike,
        train: bool,
        download: bool,
        classes_list: list[list],
        downsample_size: int | None = None,
    ):
        return get_split_dataloader_dict(
            dset_name=cls.dset_name,
            batch_size=batch_size,
            data_path=data_path,
            train=train,
            download=download,
            classes_list=classes_list,
            downsample_size=downsample_size,
        )


class SplitMNIST(SplitSet):
    dset_name: str = "mnist"

    def __new__(
        cls,
        *,
        batch_size,
        data_path,
        train,
        download,
        classes_list,
        downsample_size=None,
    ):
        return super().__new__(
            cls,
            batch_size=batch_size,
            data_path=data_path,
            train=train,
            download=download,
            classes_list=classes_list,
            downsample_size=downsample_size,
        )


class SplitCIFAR10(SplitSet):
    dset_name: str = "cifar10"

    def __new__(
        cls,
        *,
        batch_size,
        data_path,
        train,
        download,
        classes_list,
        downsample_size=None,
    ):
        return super().__new__(
            cls,
            batch_size=batch_size,
            data_path=data_path,
            train=train,
            download=download,
            classes_list=classes_list,
            downsample_size=downsample_size,
        )


class SplitCIFAR100(SplitSet):
    dset_name: str = "cifar100"

    def __new__(
        cls,
        *,
        batch_size,
        data_path,
        train,
        download,
        classes_list,
        downsample_size=None,
    ):
        return super().__new__(
            cls,
            batch_size=batch_size,
            data_path=data_path,
            train=train,
            download=download,
            classes_list=classes_list,
            downsample_size=downsample_size,
        )


class SplitFMNIST(SplitSet):
    dset_name: str = "fmnist"

    def __new__(
        cls,
        *,
        batch_size,
        data_path,
        train,
        download,
        classes_list,
        downsample_size=None,
    ):
        return super().__new__(
            cls,
            batch_size=batch_size,
            data_path=data_path,
            train=train,
            download=download,
            classes_list=classes_list,
            downsample_size=downsample_size,
        )


class PermutedSet:
    dset_name: str

    def __new__(
        cls,
        *,
        batch_size: int,
        data_path: str | os.PathLike,
        train: bool,
        download: bool,
        seed: int,
        ptasks: int,
        downsample_size: int | None = None,
    ):
        return get_permuted_dataloader_dict(
            dset_name=cls.dset_name,
            batch_size=batch_size,
            data_path=data_path,
            train=train,
            download=download,
            seed=seed,
            ptasks=ptasks,
            downsample_size=downsample_size,
        )


class PermutedMNIST(PermutedSet):
    dset_name: str = "mnist"

    def __new__(
        cls,
        *,
        batch_size,
        data_path,
        train,
        download,
        seed,
        ptasks,
        downsample_size=None,
    ):
        return super().__new__(
            cls,
            batch_size=batch_size,
            data_path=data_path,
            train=train,
            download=download,
            seed=seed,
            ptasks=ptasks,
            downsample_size=downsample_size,
        )


class PermutedCIFAR10(PermutedSet):
    dset_name: str = "cifar10"

    def __new__(
        cls,
        *,
        batch_size,
        data_path,
        train,
        download,
        seed,
        ptasks,
        downsample_size=None,
    ):
        return super().__new__(
            cls,
            batch_size=batch_size,
            data_path=data_path,
            train=train,
            download=download,
            seed=seed,
            ptasks=ptasks,
            downsample_size=downsample_size,
        )


class PermutedCIFAR100(PermutedSet):
    dset_name: str = "cifar100"

    def __new__(
        cls,
        *,
        batch_size,
        data_path,
        train,
        download,
        seed,
        ptasks,
        downsample_size=None,
    ):
        return super().__new__(
            cls,
            batch_size=batch_size,
            data_path=data_path,
            train=train,
            download=download,
            seed=seed,
            ptasks=ptasks,
            downsample_size=downsample_size,
        )

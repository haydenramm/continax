"""
Data preprocessing pipeline for MNIST. Here, we create methods for building Permuted and Split MNIST datasets from scratch.
I have tried to use as much of the existing PyTorch infrastructure as possible.
"""

import os

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import CIFAR10, CIFAR100, MNIST

DATASET_MAPPING = {"mnist": MNIST, "cifar10": CIFAR10, "cifar100": CIFAR100}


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
            ]
        )

    vanilla_dataset = DATASET_MAPPING[dset_name](
        root=data_path,
        train=train,
        download=download,
        transform=transform,
    )
    assert len(vanilla_dataset) == 60000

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

    permuted_dataset = DATASET_MAPPING[dset_name](
        root=data_path, train=train, download=download, transform=transform
    )

    # assert len(permuted_dataset) == 60000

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
            ]
        )

    mnist_dataset = DATASET_MAPPING[dset_name](
        root=data_path,
        train=train,
        download=download,
        transform=transform,
    )
    label_mask = torch.isin(mnist_dataset.targets, torch.tensor(classes))
    indices = torch.tensor([i for (i, x) in enumerate(label_mask) if x])
    classes_subset = Subset(dataset=mnist_dataset, indices=indices)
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
        )
        for ps in permutation_seeds
    ]
    dataloaders_list.append(
        DataLoader(vanilla_dataset, batch_size=batch_size, shuffle=True)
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

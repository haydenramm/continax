import os

import matplotlib.pyplot as plt
import torch
import torchvision
from torch.utils.data import Dataset
from torchvision.datasets import MNIST

# Make sure that everything is purely deterministic
MANUAL_SEED = 42
torch.use_deterministic_algorithms(True)
torch.manual_seed(MANUAL_SEED)


class PermuteTransform:
    """Custom transform which permutes MNIST.

    @param img:  Input image, not permuted
    @return img: Image after permutation applied
    """

    def __call__(self, sample: torch.Tensor) -> torch.Tensor:
        permutation = torch.randperm(28 * 28)
        sample = sample.view(
            -1,
        )[permutation]
        sample = sample.view(-1, 28, 28)
        return sample


def visualize_dataset(dataset: Dataset, dataset_name: str) -> None:
    """Plots 9 samples from a dataset as bitmap images.

    @param dataset:      The dataset whose samples we want to visualize.
    @param dataset_name: String label denoting the name of the dataset
    """

    fig = plt.figure(figsize=(8, 8))
    cols, rows = 3, 3
    generator = torch.Generator()
    generator.manual_seed(MANUAL_SEED)
    for i in range(1, cols * rows + 1):
        sample_idx = torch.randint(len(dataset), size=(1,), generator=generator).item()
        img, label = dataset[sample_idx]
        fig.add_subplot(rows, cols, i)
        plt.imshow(img.squeeze(), cmap="gray")
        plt.title(label=label)
    fig.suptitle(dataset_name)
    plt.show()


def visualize_permutation() -> None:
    permute_transform = PermuteTransform()
    img = torch.randn(size=(1, 28, 28))
    img_permuted = permute_transform(img)

    _, axs = plt.subplots(figsize=(8, 4), nrows=1, ncols=2)
    axs[0].imshow(img.detach().numpy()[0])
    axs[0].set_title("Original image tensor")
    axs[1].imshow(img_permuted.detach().numpy()[0])
    axs[1].set_title("Permuted image tensor")
    plt.show()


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


def get_permuted_mnist_dataset(
    data_path: str | os.PathLike = "../data", train: bool = True
) -> Dataset:

    permuted_dataset = MNIST(
        root=data_path,
        train=train,
        download=True,
        transform=torchvision.transforms.Compose(
            [torchvision.transforms.ToTensor(), PermuteTransform()]
        ),
    )

    return permuted_dataset


def get_split_mnist_dataset(data_path: str = "../data"):
    raise NotImplementedError


def test_and_visualize_permutations() -> None:
    """Function for sanity-checking the permutations."""

    vanilla_train_set = get_vanilla_mnist_dataset()
    permuted_train_set = get_permuted_mnist_dataset()

    visualize_permutation()
    visualize_dataset(dataset=vanilla_train_set, dataset_name="MNIST")
    visualize_dataset(dataset=permuted_train_set, dataset_name="Permuted MNIST")


if __name__ == "__main__":
    test_and_visualize_permutations()

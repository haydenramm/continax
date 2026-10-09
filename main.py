from turn_and_face_the_strange.utils.data_pipeline import (
    get_permuted_mnist_dataset,
    get_split_mnist_dataset,
    get_vanilla_mnist_dataset,
)


def main():
    data_path = "./data"
    vanilla_mnist = get_vanilla_mnist_dataset(data_path=data_path)
    permuted_mnist = get_permuted_mnist_dataset(data_path=data_path)
    ones_zeros_dataset = get_split_mnist_dataset(data_path=data_path)


if __name__ == "__main__":
    main()

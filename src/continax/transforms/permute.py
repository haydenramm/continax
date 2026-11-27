import torch


class PermuteTransform:
    """Custom transform which permutes MNIST.

    @param img:  Input image, not permuted
    @return img: Image after permutation applied

    """

    def __init__(self, *, img_size, seed: int = 42):
        """
        Initialization function for the Permutation Transform. Performs a fixed
        pseudorandom permutation on all images in a dataset, seeded.

        @param img_size: Size of the image tensor.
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

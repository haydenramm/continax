import torch
import torch.nn.functional as F
from torch import nn


class MLP(nn.Module):
    def __init__(
        self,
        layer_sizes: list[int],
        activation_key: str,
    ) -> None:
        """Initialization function for Multilayer Perceptron Model.

        @param layer_sizes:    Sizes of the hidden layers as a list of integers.
        @param activation_key: Activation function selection, as a string.
        """
        super().__init__()
        activation_dict: dict = {"relu": F.relu, "sigmoid": F.sigmoid, "tanh": F.tanh}

        self.layer_sizes = layer_sizes
        if not layer_sizes[0] == 784:
            raise ValueError("First layer size for MNIST must be 784.")
        if not layer_sizes[-1]:
            raise ValueError("Final layer size for MNIST must be 10.")

        self.layers = [
            nn.Linear(layer_sizes[i], layer_sizes[i + 1])
            for i in range(len(layer_sizes) - 1)
        ]

        self.activation = activation_dict[activation_key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the network. Note: returns the logits,
        not the probabilities.

        @param x:    Input (data) tensor.
        @return out: Logits (pre-softmax) across all classes.
        """
        out = x.view(x.shape[0], -1)
        for l in self.layers[:-1]:
            out = l(self.activation(out))
        out = self.layers[-1](out)
        return out


if __name__ == "__main__":
    layer_sizes = [784, 400, 10]
    model = MLP(layer_sizes=layer_sizes, activation_key="relu")
    out = model(torch.randn(size=(10, 28, 28)))
    assert out.shape == torch.Size((10, 10))

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, layer_sizes: list[int], activation_key: str) -> None:
        """Initialization function for Multilayer Perceptron Model.

        @param layer_sizes:        Sizes of the hidden layers as a list of integers.
        @param activation_key:     Activation function selection, as a string.
        """
        super().__init__()
        activation_dict: dict[str, nn.Module] = {
            "relu": nn.ReLU,
            "sigmoid": nn.Sigmoid,
            "tanh": nn.Tanh,
        }
        self.layer_sizes = layer_sizes
        if not layer_sizes[0] == 784:
            raise ValueError("First layer size for MNIST must be 784.")
        if not layer_sizes[-1] == 10:
            raise ValueError("Final layer size for MNIST must be 10.")

        layers = []

        self.activation = activation_dict[activation_key]()
        for i in range(len(layer_sizes) - 2):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            layers.append(self.activation)
        layers.append(nn.Linear(layer_sizes[-2], layer_sizes[-1]))

        self.sequential = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the network. Note: returns the logits,
        not the probabilities.

        @param x:    Input (data) tensor.
        @return out: Logits (pre-softmax) across all classes.
        """
        out = x.view(x.shape[0], -1)
        out = self.sequential(out)
        return out


if __name__ == "__main__":
    layer_sizes = [784, 400, 10]
    model = MLP(layer_sizes=layer_sizes, activation_key="relu")
    out = model(torch.randn(size=(10, 28, 28)))
    assert out.shape == torch.Size((10, 10))

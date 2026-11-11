import torch
from torch import nn

# Dictionary of mappings from activation selection to nn Module
ACTIVATION_DICT: dict[str, nn.Module] = {
    "relu": nn.ReLU,
    "sigmoid": nn.Sigmoid,
    "tanh": nn.Tanh,
}


class MLP(nn.Module):
    def __init__(
        self,
        layer_sizes: list[int] | None = None,
        activation_key: str = "relu",
    ) -> None:
        """Initialization function for Multilayer Perceptron Model. Note that the final layer has NO bias.

        @param layer_sizes:        Sizes of the hidden layers as a list of integers.
        @param activation_key:     Activation function selection, as a string.
        """
        super().__init__()

        if layer_sizes is None:
            layer_sizes = [784, 512, 512, 10]

        self.layer_sizes = layer_sizes
        self.activation_key = activation_key
        self.activation = ACTIVATION_DICT[self.activation_key]()
        self._build_net()

    def __repr__(self):
        return f"MLP nn.Module --- {self.layer_sizes=}"

    def _build_net(self) -> None:
        """Constructs the network as a nn.Sequential module."""

        if not self.layer_sizes[0] == 784:
            raise ValueError("First layer size for MNIST must be 784.")
        if not self.layer_sizes[-1] == 10:
            raise ValueError("Final layer size for MNIST must be 10.")

        layers = []

        for i in range(len(self.layer_sizes) - 2):
            layers.append(nn.Linear(self.layer_sizes[i], self.layer_sizes[i + 1]))
            layers.append(self.activation)
        layers.append(nn.Linear(self.layer_sizes[-2], self.layer_sizes[-1], bias=False))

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
    model = MLP()
    out = model(torch.randn(size=(10, 28, 28)))
    assert out.shape == torch.Size((10, 10))

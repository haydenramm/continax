"""
Plotting methods, etc.
"""

import matplotlib.pyplot as plt
from torch import nn


class Visualizer:
    """Class for producing visual plots of the model prediction."""

    def __init__(self, model: nn.Module):
        self.model = model


class VCLVisualizer(Visualizer):
    def __init__(self, model):
        super().__init__(model)

    def ramm_hinton(self, mu, sigma, *, axs_i):
        """Generate Ramm-Hinton plot for mu and sigma for a single parameter."""
        raise NotImplementedError

    def visualize_distribution(self):
        mus = self.model.mus
        vs = self.model.vs

        ncols = 3
        nrows = len(mus) // 3 + 1

        fig, axs = plt.subplots(ncols=ncols, nrows=nrows)

        for idx, (name, mu, sigma) in enumerate(
            zip(mus.keys(), mus.values(), vs.values())
        ):
            i = idx // 3
            j = idx % 3
            axs[i][j].set_title(f"μ & σ for {name}")
            self.ramm_hinton(mu, sigma, axs_i=axs[i][j])
            axs[i][j].set_xticks([])
            axs[i][j].set_yticks([])

        fig.suptitle("Ramm-Hinton Plots for VCL Network")
        fig.tight_layout()
        plt.show()


if __name__ == "__main__":
    plt.show()

"""
Plotting methods, etc.
"""

import jax.numpy as jnp
import matplotlib.pyplot as plt


class Visualizer:
    """Class for producing visual plots of the model prediction."""

    def __init__(self, stats: dict, epochs: list):
        self.stats = stats
        self.epochs = epochs

    def plot(self):
        fig, axs = plt.subplots()
        no_tasks = len(self.stats)
        total_epochs = sum(self.epochs)

        x = jnp.arange(total_epochs)

        for i in range(no_tasks):
            axs.plot(x, self.stats[i]["accs"], label=f"task {i}")

        axs.legend()

        offset = 0
        for e in self.epochs:
            offset += e
            axs.vlines(x=offset, ymin=0, ymax=1, colors="k", linestyles="--")

        plt.show()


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

"""
Implementation of the Variational Online Gauss-Newton (VOGN) algorithm
for training an exponential family distribution over model parameters
via natural gradient variational inference (NGVI).

Based on the work of ME Khan, K Osawa et al. in these papers:
[arXiv:1806.04854v3]
[arXiv:1906.02506v2]

Essentially, we are just performing an ADAM-esque gradient descent optimizer
to the natural parameters of a distribution, rather than performing (e.g.) ADAM
directly on the parameters of the model.
"""


class VOGN:
    """VOGN algorithm class."""

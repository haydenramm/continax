from .algorithm import Algorithm


class LWF(Algorithm):
    """Learning without forgetting algorithm."""

    def __init__(self, model, dataloader_dict, optimizer):
        super().__init__(model, dataloader_dict, optimizer)

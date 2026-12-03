from continax.algorithms import Algorithm


class VCL(Algorithm):
    def __init__(self, model, dataloader_dict, optimizer):
        super().__init__(model, dataloader_dict, optimizer)

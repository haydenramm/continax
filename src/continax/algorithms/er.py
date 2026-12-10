from .algorithm import Algorithm


class ExperienceReplay(Algorithm):
    def __init__(self, model, dataloader_dict, optimizer):
        super().__init__(model, dataloader_dict, optimizer)

        self.buffer

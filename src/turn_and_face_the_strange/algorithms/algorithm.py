from abc import ABC, abstractmethod


class Algorithm(ABC):
    """Base class for algorithms."""

    @abstractmethod
    def run_tasks(self):
        pass

    @abstractmethod
    def _run_single_task(self):
        pass

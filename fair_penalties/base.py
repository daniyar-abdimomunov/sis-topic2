from numpy import ndarray
from torch import Tensor
from torch.nn import Module, BCELoss, functional as F

class _BCELoss(BCELoss):
    def forward(self, input: Tensor, target: Tensor, weight: Tensor | None = None) -> Tensor:
        """
        Runs the forward pass.
        """
        return F.binary_cross_entropy(
            input, target, weight=weight, reduction=self.reduction
        )


class BaseFairPenalty(Module):
    def __init__(self):
        super(BaseFairPenalty, self).__init__()
        self.__name__ = 'BaseFairPenalty'

    def criterion(
            self,
            probs: Tensor,
            labels: Tensor,
            s: Tensor,
    ):
        pass

    def forward(
            self,
            probs: Tensor,
            labels: Tensor,
            s: Tensor,
    ):
        criterion = 0
        # logic to handle multiple sensitive attributes
        for i in range(s.shape[1]):
            criterion += self.criterion(probs=probs, labels=labels, s=s[:, [i]])
        # aggregate score using simple average
        criterion /= s.shape[1] if s.shape[1] > 0 else 0

        return criterion


def using_numpy(fn):
    def new_fn(
            probs: ndarray | Tensor,
            labels: ndarray | Tensor,
            s: ndarray | Tensor
    ):
        """
        decorator function to allow numpy ndarray to be passed to score functions
        """
        _probs, _labels, _s = [
            Tensor(data) if type(data) != Tensor else data
            for data in (probs, labels, s)
        ]
        _probs, _labels, _s = [
            data.unsqueeze(-1) if len(data.shape) == 1 else data
            for data in (_probs, _labels, _s)
        ]
        return float(fn(_probs, _labels, _s))
    return new_fn
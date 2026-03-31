from torch import Tensor
from torch.nn import BCELoss, functional as F

class _BCELoss(BCELoss):
    def forward(self, input: Tensor, target: Tensor, weight: Tensor | None = None) -> Tensor:
        """
        Runs the forward pass.
        """
        return F.binary_cross_entropy(
            input, target, weight=weight, reduction=self.reduction
        )
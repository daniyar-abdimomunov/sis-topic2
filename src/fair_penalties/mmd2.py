from torch import diag, exp, mm, tensor, Tensor

from src.fair_penalties.base import BaseFairPenalty, using_numpy

def rbf_kernel(x, y, gamma=None):
        """
        RBF kernel for probability vectors.
        x: (n, d), y: (m, d)
        """
        x_norm = (x ** 2).sum(dim=1, keepdim=True)
        y_norm = (y ** 2).sum(dim=1, keepdim=True).t()
        dist = x_norm + y_norm - 2.0 * mm(x, y.t())

        if gamma is None:
            gamma = 1.0 / (dist.median().detach() + 1e-8)

        return exp(-gamma * dist)

def rbf_kernel_probs(x, y, gamma=10.0):
    dist = (x - y.T) ** 2
    return exp(-gamma * dist)


class MMD2(BaseFairPenalty):
    def __init__(self, kernel=rbf_kernel_probs, min_samples=2):
        super(MMD2, self).__init__()
        self.__name__ = 'MMD2'
        self.kernel = kernel
        self.min_samples = min_samples

    def criterion(self, probs, s, **kwargs):

        # Split by sensitive attribute
        probs_s0 = probs[s == 0].unsqueeze(1)
        probs_s1 = probs[s == 1].unsqueeze(1)

        n = probs_s0.size(0)
        m = probs_s1.size(0)


        # If a group is too small, skip penalty
        if n < self.min_samples or m < self.min_samples:
            return tensor(0.0, device=probs.device, requires_grad=True)

        K00 = self.kernel(probs_s0, probs_s0)
        K11 = self.kernel(probs_s1, probs_s1)
        K01 = self.kernel(probs_s0, probs_s1)

        # Remove diagonals for unbiased estimator
        K00 = K00 - diag(diag(K00))
        K11 = K11 - diag(diag(K11))

        mmd2 = (
            K00.sum() / (n * (n - 1))
            + K11.sum() / (m * (m - 1))
            - 2.0 * K01.mean()
        )

        return mmd2

@using_numpy
def mmd2_score(
        probs: Tensor,
        labels: Tensor,
        s: Tensor
) -> float():
    score = MMD2().forward(probs, labels, s)
    return score






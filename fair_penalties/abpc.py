from numpy import abs, linspace, trapezoid
from scipy.stats import gaussian_kde
from torch import tensor, Tensor

from fair_penalties.base import BaseFairPenalty, using_numpy

# adapted ABPC as extension of nn.Model from original implementation  https://github.com/ahxt/new_metric_for_demographic_parity
class ABPC(BaseFairPenalty):
    def __init__(self, bw_method='scott', sample_n=5000):
        super(ABPC, self).__init__()
        self.__name__ = 'ABPC'
        self.bw_method = bw_method
        self.sample_n = sample_n

    def criterion(self, probs, labels, s):
        # Flatten the input arrays
        probs = probs.ravel()
        labels = labels.ravel()
        s = s.ravel()

        # Extract the predicted values for each group
        probs_s1 = probs[s == 1]
        probs_s0 = probs[s == 0]

        # Avoid groups with single elements
        if probs_s1.numel() <=1 or probs_s0.numel() <=1:
            return tensor(0.0, device=probs.device)

        # Compute the kernel density estimation (KDE) for each group
        kde0 = gaussian_kde(probs_s0.detach(), bw_method=self.bw_method)
        kde1 = gaussian_kde(probs_s1.detach(), bw_method=self.bw_method)

        # Generate a set of x values for the integration
        x = linspace(0, 1, self.sample_n)

        # Evaluate the KDEs at the x values
        kde1_x = kde1(x)
        kde0_x = kde0(x)

        # Compute the area between the two KDEs using the trapezoidal rule
        abpc = trapezoid(abs(kde0_x - kde1_x), x)

        # Return the computed ABPC value
        return abpc

@using_numpy
def abpc_score(
        probs: Tensor,
        labels: Tensor,
        s: Tensor,
) -> float():
    score = ABPC().forward(probs, labels, s)
    return score

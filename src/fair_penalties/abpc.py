from torch import abs, device, exp, linspace, pi, sum, tensor, Tensor

from src.fair_penalties.base import BaseFairPenalty, using_numpy

# adapted ABPC as extension of nn.Model from original implementation  https://github.com/ahxt/new_metric_for_demographic_parity
class ABPC(BaseFairPenalty):
    def __init__(self, num_grid=2000, sigma=0.05, device: device = device("cpu")):
        super(ABPC, self).__init__()
        self.__name__ = 'ABPC'
        self.num_grid = num_grid
        self.sigma = sigma
        self.device = device

        # fixed grid from 0 to 1
        grid = linspace(0, 1, num_grid, device=self.device)
        self.register_buffer("grid", grid)  # grid shape: [num_grid]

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

        # expand distances for broadcast
        diff1 = self.grid.unsqueeze(1) - probs_s1.unsqueeze(0)
        diff0 = self.grid.unsqueeze(1) - probs_s0.unsqueeze(0)

        # Gaussian kernel
        kde0 = exp(-0.5 * (diff0 / self.sigma) ** 2)
        kde1 = exp(-0.5 * (diff1 / self.sigma) ** 2)

        # normalize area under kernel (= 1)
        kde0 = kde0 / (self.sigma * (2 * pi) ** 0.5)
        kde1 = kde1 / (self.sigma * (2 * pi) ** 0.5)

        # average to get density estimate
        f0 = kde0.mean(dim=1)  # (num_grid,)
        f1 = kde1.mean(dim=1)

        # difference and L1 area
        diff_pdf = abs(f0 - f1)

        # approximate integral by sum
        step = 1.0 / (self.num_grid - 1)
        abpc = sum(diff_pdf) * step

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

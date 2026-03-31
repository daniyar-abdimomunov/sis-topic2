from torch import abs, mean, log, tensor,Tensor

from src.fair_penalties.base import BaseFairPenalty, using_numpy

class LEO(BaseFairPenalty):
    def __init__(self, eps=1e-8):
        super(LEO, self).__init__()
        self.__name__ = 'LEO'
        self.eps = eps  # to prevent log(0)

    def criterion(
            self,
            probs: Tensor,
            labels: Tensor,
            s: Tensor,
    ):
        # filter only for positive (labels=1) cases
        mask_y1 = (labels == 1)
        probs_y1 = probs[mask_y1]
        s_y1 = s[mask_y1]

        # Avoid empty groups
        if probs_y1.numel() == 0:
            return tensor(0.0, device=probs.device)

        # separate predictions by sensitive attribute
        probs_s0 = probs_y1[s_y1 == 0]
        probs_s1 = probs_y1[s_y1 == 1]

        # Avoid empty groups
        if probs_s1.numel() == 0 or probs_s0.numel() == 0:
            return tensor(0.0, device=probs.device)

        # compute expected means
        E_s0 = mean(1 + log(probs_s0 + self.eps))
        E_s1 = mean(1 + log(probs_s1 + self.eps))

        # find absolute difference between expected values
        leo = abs(E_s1 - E_s0)

        return leo

@using_numpy
def leo_score(
        probs: Tensor,
        labels: Tensor,
        s: Tensor,
) -> float():
    score = LEO().forward(probs, labels, s)
    return score

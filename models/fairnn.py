from torch import empty, Tensor
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from models.nn import BaseNN
from fair_penalties.leo import LEO
from fair_penalties.abpc import ABPC
from fair_penalties.mmd2 import MMD2

class FairNN(BaseNN):
    def __init__(
            self,
            penalty_term: str = 'LEO',
            penalty_lambda: float = 0.1,
            **kwargs
    ):
        super(FairNN, self).__init__(**kwargs)
        self.penalty_lambda = penalty_lambda
        self.penalty_term = penalty_term
        match self.penalty_term:
            case 'LEO': self.l = LEO()
            case 'ABPC': self.l = ABPC()
            case 'MMD2': self.l = MMD2()
            case _:
                self.penalty_term = 'LEO'
                self.l = LEO()

    def criterion(
            self,
            proba: Tensor,
            labels: Tensor,
            s: Tensor = empty([0,0]),
    ):
        base_loss = self.loss(proba, labels)
        fair_penalty = self.penalty_lambda * self.l(proba, labels, s)

        loss = base_loss + fair_penalty
        batch_losses = {
            'Loss': loss.item(),
            'Base Loss': base_loss.item(),
            self.penalty_term : fair_penalty.item(),
        }

        return loss, batch_losses


    def fit(
            self,
            X: Tensor,
            y: Tensor,
            s: Tensor | None = None,
            val_X: Tensor | None = None,
            val_y: Tensor | None = None,
            val_s: Tensor | None = None,
            batch_size: int = 128,
            epochs: int = 100,
    ):
        if s is None:
            raise Exception('Tensor `s` of sensitive attributes must be provided.')
        dataset = TensorDataset(X, y, s)
        train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        self.fit_loop(train_loader, val_X, val_y, val_s, epochs)
        return

    def prep_history_plot(self):
        fig = super(FairNN, self).prep_history_plot()
        fig.update_layout(
            title=f'Training History (Penalty Term: {self.penalty_term}; Penalty Lambda: {self.penalty_lambda})'
        )
        return fig







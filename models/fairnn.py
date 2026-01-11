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
            val_X: Tensor | None  = None,
            val_y: Tensor | None  = None,
            val_s: Tensor | None  = None,
            batch_size: int = 128,
            epochs: int = 100,
    ):
        if s is None:
            raise Exception('Tensor `s` of sensitive attributes must be provided.')
        dataset = TensorDataset(X, y, s)
        train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        total_batches = epochs * len(train_loader)

        with tqdm(total=total_batches, unit="batch") as pbar:
            for epoch in range(epochs):
                self.model.train()
                history_epoch= dict()

                for inputs, labels, sens in train_loader:
                    inputs, labels, sens = inputs.to(self.device).float(), labels.to(self.device).float(), sens.to(self.device).float()
                    self.optimizer.zero_grad()

                    proba = self.model(inputs)
                    loss, batch_losses = self.criterion(proba, labels, sens)
                    loss.backward()
                    self.optimizer.step()

                    pbar.update(1)
                    for k, v in batch_losses.items():
                        v /= len(train_loader)
                        history_epoch[k] = v + history_epoch[k] if k in history_epoch.keys() else v

                # track validation scores
                if val_X is not None and val_y is not None:
                    history_epoch.update(self.val_step(val_X, val_y, val_s))

                self.history.append(history_epoch)
                pbar.set_postfix({'loss': self.history[-1]['Loss']})
        return

    def prep_history_plot(self):
        fig = super(FairNN, self).prep_history_plot()
        fig.update_layout(
            title=f'Training History (Penalty Term: {self.penalty_term}; Penalty Lambda: {self.penalty_lambda})'
        )
        return fig







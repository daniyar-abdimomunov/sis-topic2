from torch import empty, Tensor
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import matplotlib.pyplot as plt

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
        self.history = {
            'Loss': [],
            'Base Loss': [],
            penalty_term: [],
        }

    def criterion(
            self,
            proba: Tensor,
            labels: Tensor,
            s: Tensor = empty([0,0]),
    ):
        base_loss = self.loss(proba, labels)
        fair_penalty = self.penalty_lambda * self.l(proba, labels, s)

        loss = base_loss + fair_penalty

        return loss, base_loss, fair_penalty


    def fit(
            self,
            X: Tensor,
            y: Tensor,
            s: Tensor | None = None,
            batch_size: int = 128,
            epochs: int = 100,
    ):
        if s is None:
            raise Exception('Tensor `s` of sensitive attributes must be provided.')
        dataset = TensorDataset(X, y, s)
        train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        total_batches = epochs * len(train_loader)

        self.model.train()
        with tqdm(total=total_batches, unit="batch") as pbar:
            for epoch in range(epochs):
                for loss_name in self.history.keys():
                    self.history[loss_name].append(0)

                for inputs, labels, sens in train_loader:
                    inputs, labels, sens = inputs.to(self.device).float(), labels.to(self.device).float(), sens.to(self.device).float()
                    self.optimizer.zero_grad()

                    proba = self.model(inputs)
                    loss, base_loss, fair_penalty = self.criterion(proba, labels, sens)
                    # sum up all batch losses for epoch loss
                    for loss_name, batch_loss in zip(self.history.keys(), [loss, base_loss, fair_penalty]):
                        self.history[loss_name][-1] += batch_loss.item()

                    loss.backward()
                    self.optimizer.step()

                    pbar.update(1)

                # get average losses for the epoch
                for loss_name in self.history.keys():
                    self.history[loss_name][-1] /= len(train_loader)
                pbar.set_postfix({"loss": self.history['Loss'][-1]})
        return

    def prep_history_plot(self):
        super(FairNN, self).prep_history_plot()
        plt.title(f'Loss History\n'
                  f'Penalty Term:{self.penalty_term}; Penalty Lambda:{self.penalty_lambda}')
        return






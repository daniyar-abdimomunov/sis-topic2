import matplotlib.pyplot as plt
from torch import device, manual_seed, no_grad, Tensor
from torch.nn import BCELoss, Dropout, GELU, Linear, Module, Sequential, Sigmoid
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

class BaseNN(Module):
    def __init__(
            self,
            input_dim: int,
            hidden_units: int = 256,
            dropout_rate: float = 0.1,
            device: device = device("cpu"),
            seed: int = None
    ):
        super(BaseNN, self).__init__()
        self.device = device
        manual_seed(seed) if seed is not None else None

        layers = [
            Linear(input_dim, hidden_units),
            GELU(),
            Dropout(dropout_rate),
            Linear(hidden_units, hidden_units),
            GELU(),
            Dropout(dropout_rate),
            Linear(hidden_units, hidden_units),
            GELU(),
            Dropout(dropout_rate),
            Linear(hidden_units, 1),  # output logits
            Sigmoid()  # output probabilities
        ]

        self.model = Sequential(*layers)
        self.model.to(self.device)
        self.loss = BCELoss()
        self.optimizer = Adam(self.model.parameters())
        self.history = {'Loss': []}
        return

    def forward(self, X: Tensor) -> Tensor:
        return self.model(X.float())

    def criterion(
            self,
            proba: Tensor,
            labels: Tensor,
    ):
        loss = self.loss(proba, labels)
        return loss

    def fit(
            self,
            X: Tensor,
            y: Tensor,
            batch_size: int = 128,
            epochs: int = 100
    ):
        dataset = TensorDataset(X, y)
        train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        total_batches = epochs * len(train_loader)

        self.model.train()
        with tqdm(total=total_batches, unit="batch") as pbar:
            for epoch in range(epochs):
                self.history['Loss'].append(0)

                for inputs, labels in train_loader:
                    inputs, labels = inputs.to(self.device).float(), labels.to(self.device).float()
                    self.optimizer.zero_grad()

                    proba = self.model(inputs)
                    loss = self.criterion(proba, labels)
                    self.history['Loss'][-1] += loss.item()

                    loss.backward()
                    self.optimizer.step()

                    pbar.update(1)

                # get average loss for the epoch
                self.history['Loss'][-1] /= len(train_loader)
                pbar.set_postfix({"loss": self.history['Loss'][-1]})
        return

    def prep_history_plot(self):
        for loss in self.history.keys():
            plt.plot(self.history[loss], label=loss)
        plt.title(f'Loss History\n')
        plt.xlabel('Epoch')
        plt.legend()
        plt.ylim(0, )
        return

    def plot_history(self):
        self.prep_history_plot()
        plt.show()
        return

    def predict(
            self,
            X: Tensor,
            output_type: str = None,
            threshold: float = 0.5,
    ) -> Tensor:
        self.model.eval()
        with no_grad():
            inputs = X.to(self.device).float()
            proba = self.model(inputs)
            if output_type == 'proba':
                return proba
            else:
                preds = (proba >= threshold).float()
                return preds


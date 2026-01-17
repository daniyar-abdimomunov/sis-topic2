from fairlearn.metrics import demographic_parity_ratio, equalized_odds_ratio
from numpy import ndarray
from pandas import DataFrame
from plotly.subplots import make_subplots
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score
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
        self.history = list(dict())
        return

    def forward(self, X: Tensor) -> Tensor:
        return self.model(X.float())

    def criterion(
            self,
            proba: Tensor,
            labels: Tensor,
    ):
        loss = self.loss(proba, labels)
        batch_losses = {'Loss' : loss.item()}
        return loss, batch_losses

    def fit_loop(
            self,
            train_loader: DataLoader,
            val_X: Tensor | None = None,
            val_y: Tensor | None = None,
            val_s: Tensor | None = None,
            epochs: int = 100,
    ):
        total_batches = epochs * len(train_loader)

        with tqdm(total=total_batches, unit="batch") as pbar:
            for epoch in range(epochs):
                self.model.train()
                history_epoch= dict()

                for batch in train_loader:
                    batch = [d.to(self.device).float() for d in batch]
                    inputs = batch.pop(0)
                    self.optimizer.zero_grad()

                    proba = self.model(inputs)
                    loss, batch_losses = self.criterion(proba, *batch)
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

    def fit(
            self,
            X,
            y,
            val_X: Tensor | None = None,
            val_y: Tensor | None = None,
            val_s: Tensor | None = None,
            batch_size: int = 128,
            epochs: int = 100,
    ):
        dataset = TensorDataset(X, y)
        train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        self.fit_loop(train_loader, val_X, val_y, val_s, epochs)
        return

    def val_step(
            self,
            val_X: Tensor,
            val_y: Tensor | ndarray,
            val_s: Tensor | ndarray | None = None,
            threshold: float = 0.5,
    ):
        self.model.eval()
        val_proba = self.model(val_X).detach().numpy()
        val_label = val_proba >= threshold

        evaluation = {
            'Accuracy':  accuracy_score(val_y, val_label),
            'ROC-AUC': roc_auc_score(val_y, val_proba),
            'PR-AUC': average_precision_score(val_y, val_proba),
        }

        if val_s is not None:
            evaluation.update({
                'Demographic Parity': demographic_parity_ratio(val_y, val_label, sensitive_features=val_s),
                'Equalised Odds': equalized_odds_ratio(val_y, val_label, sensitive_features=val_s)
            })

        for key in evaluation.copy().keys():
            evaluation[f'Eval {key}'] = evaluation.pop(key)

        return evaluation

    def prep_history_plot(self):
        h = DataFrame(self.history)

        val_cols = [col for col in h.columns if col.lower().startswith('eval')]
        loss_cols = list(set(h.columns) - set(val_cols))

        fig1 = h.plot(y=val_cols,line_dash_sequence=['dash'],backend='plotly')
        fig1.update_layout(yaxis_range=[0, 1])
        fig2 = h.plot(
            y=loss_cols,
            title='Loss History',
            backend='plotly',
        )

        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=(
                "Loss (*lower is better)",
                "Evaluation Metrics (*higher is better)")
            )
        for i, figure in enumerate([fig2, fig1]):
            for trace in range(len(figure["data"])):
                fig.add_trace(figure["data"][trace], row=1, col=i + 1)

        fig.update_layout(
            title='Training History',
            xaxis_title='Epoch')
        return fig

    def plot_history(self):
        fig = self.prep_history_plot()
        fig.show()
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


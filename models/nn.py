from copy import deepcopy
from fairlearn.metrics import demographic_parity_ratio, equalized_odds_ratio
from numpy import ndarray, nan_to_num
from pandas import DataFrame
from plotly.subplots import make_subplots
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score
from torch import device, manual_seed, no_grad, Tensor
from torch.nn import BCELoss, Dropout, GELU, Linear, Module, Sequential, Sigmoid
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from fair_penalties.base import BaseFairPenalty

class EarlyStopping:
    def __init__(
            self,
            patience: int = 30,
            min_delta: float = 0,
            min_epoch: int = 0,
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.min_epoch = min_epoch
        self.counter = 0
        self.best_score = None

    def __call__(
            self,
            model,
            epoch,
            val_score,
    ):
        if self.best_score is None:
            self.best_score = val_score
            self.best_weights = deepcopy(model.state_dict())
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience and epoch > self.min_epoch:
                model.load_state_dict(self.best_weights)
                return True
        else:
            self.best_score = val_score
            self.best_weights = deepcopy(model.state_dict())
            self.counter = 0
        return False


class BaseNN(Module):
    def __init__(
            self,
            input_dim: int,
            hidden_units: int = 256,
            dropout_rate: float = 0.1,
            device: device = device("cpu"),
            seed: int = None,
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

    def penalised(
            self,
            criterion,
            l: BaseFairPenalty,
            penalty_lambda: float = 0.1,
    ):
        def penalised_criterion(
                proba: Tensor,
                labels: Tensor,
                s: Tensor,
        ):
            base_loss, batch_losses = criterion(proba, labels)
            fair_penalty = penalty_lambda * l(proba, labels, s)
            loss = base_loss + fair_penalty

            batch_losses = {
                'Loss': loss.item(),
                'Base Loss': base_loss.item(),
                l.__name__: fair_penalty.item(),
            }
            return loss, batch_losses

        return penalised_criterion

    def fit(
            self,
            X: Tensor,
            y: Tensor,
            s: Tensor | None = None,
            val_X: Tensor | None = None,
            val_y: Tensor | None = None,
            val_s: Tensor | None = None,
            batch_size: int = 128,
            epochs: int = 200,
            patience: int | None = None,
            min_delta: float | None = 0,
            min_epoch: int = 0,
            Penalty: BaseFairPenalty = None,
            penalty_lambda: float = 0.5,
    ):
        # setup training
        penalised = Penalty and s is not None and penalty_lambda != 0
        if penalised:
            self.criterion = self.penalised(self.criterion, Penalty, penalty_lambda)

        # prepare data and batches
        tensors = [
            tensor
            for tensor in [
                X,
                y,
                *([s] if penalised else []),
            ]
        ]
        tensor_dataset = TensorDataset(*tensors)
        train_loader = DataLoader(tensor_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

        # early-stopping variables
        if patience is not None and min_delta is not None:
            early_stopping = EarlyStopping(patience=patience, min_delta=min_delta, min_epoch=min_epoch)
        else:
            early_stopping = None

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

                # track validation scores, perform early stopping
                if val_X is not None and val_y is not None:
                    val_score, evaluation = self.val_step(val_X, val_y, val_s)
                    history_epoch.update(evaluation)
                    if early_stopping and early_stopping(self.model, epoch, val_score):
                        return

                self.history.append(history_epoch)
                pbar.set_postfix({'loss': self.history[-1]['Loss']})
        return

    def val_step(
            self,
            val_X: Tensor,
            val_y: Tensor | ndarray,
            val_s: Tensor | ndarray ,
            threshold: float = 0.5,
    ):
        self.model.eval()
        val_proba = self.model(val_X).detach().numpy()
        val_label = val_proba >= threshold

        acc = accuracy_score(val_y, val_label)
        roc_auc  = roc_auc_score(val_y, val_proba)
        pr_auc = average_precision_score(val_y, val_proba)
        dp = nan_to_num(demographic_parity_ratio(val_y, val_label, sensitive_features=val_s))
        eo = nan_to_num(equalized_odds_ratio(val_y, val_label, sensitive_features=val_s))

        val_score = 0.25 * (roc_auc + pr_auc + dp + eo)

        evaluation = {
            'Eval Accuracy': acc,
            'Eval ROC-AUC': roc_auc,
            'Eval PR-AUC': pr_auc,
            'Eval Demographic Parity': dp,
            'Eval Equalised Odds': eo,
            'Eval Score': val_score,
        }

        return val_score, evaluation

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


from copy import deepcopy
from fairlearn.metrics import demographic_parity_ratio, equalized_odds_ratio
from numpy import ndarray, nan_to_num
from pandas import DataFrame
from plotly.subplots import make_subplots
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score
from tensordict import TensorDict
from torch import concat, device, manual_seed, no_grad, Tensor
from torch.nn import Dropout, GELU, Linear, Module, Sequential, Sigmoid
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from typing import Callable, Optional

from fair_penalties.base import BaseFairPenalty
from fair_penalties.base import _BCELoss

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
        return

    def __call__(
            self,
            model,
            epoch,
            val_score,
    ) -> bool:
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


class FairNN(Module):
    def __init__(
            self,
            input_dim: int,
            hidden_units: int = 256,
            dropout_rate: float = 0.1,
            device: device = device("cpu"),
            seed: int = None,
    ):
        super(FairNN, self).__init__()
        self.device = device
        manual_seed(seed) if seed is not None else None
        self.seed = seed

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
        self.loss = _BCELoss()
        self.history = list(dict())
        return

    def forward(self, X: Tensor) -> Tensor:
        return self.model(X.float())

    def criterion(
            self,
            proba: Tensor,
            labels: Tensor,
            weight: Optional[Tensor] = None,
    ) -> (Tensor, dict):
        loss = self.loss(proba, labels, weight)
        batch_losses = {'Loss' : loss.item()}
        return loss, batch_losses

    def penalised(
            self,
            criterion,
            l: BaseFairPenalty,
            penalty_lambda: float,
    ) -> Callable:
        def penalised_criterion(
                proba: Tensor,
                labels: Tensor,
                s: Tensor,
        ) -> (Tensor, dict):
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
            X: Tensor | ndarray,
            y: Tensor | ndarray,
            s: Optional[Tensor | ndarray] = None,
            sample_weight: Optional[Tensor | ndarray] = None,
            val_X: Optional[Tensor] = None,
            val_y: Optional[Tensor] = None,
            val_s: Optional[Tensor] = None,
            val_sample_weight: Optional[Tensor] = None,
            batch_size: int = 128,
            epochs: int = 40,
            early_stopping: Optional[dict | bool] = True,
            penalty_lambda: float = 0.5,
            Penalty: type[BaseFairPenalty] = None,
            penalty_kwargs: Optional[dict] = {},
    ) -> None:
        # setup optimizer
        optimizer = Adam(self.model.parameters())

        # prepare data and batches
        tensor_dict = TensorDict(
            {
                'X': Tensor(X).to(self.device).float(),
                'y': Tensor(y).to(self.device).float(),
                's': Tensor(s).to(self.device).float() if s is not None else s,
                'sample_weight': Tensor(sample_weight).to(self.device).float() if sample_weight is not None else sample_weight,
            },
            batch_size=X.shape[0],
        )
        for k, v in tensor_dict.items():
            tensor_dict[k] = v.reshape(-1, 1) if len(v.shape) == 1 else v
        tensor_dict = tensor_dict.filter_non_tensor_data()

        # setup validation
        validation = val_X is not None and val_y is not None
        if validation:
            # prepare data and batches
            tensor_dict_val = TensorDict(
                {
                    'X': Tensor(val_X).to(self.device).float() if val_X is not None else val_X,
                    'y': Tensor(val_y).to(self.device).float() if val_y is not None else val_y,
                    's': Tensor(val_s).to(self.device).float() if val_s is not None else val_s,
                    'sample_weight': Tensor(val_sample_weight).to(
                        self.device).float() if val_sample_weight is not None else val_sample_weight,
                },
                batch_size=val_X.shape[0],
            )
            for k, v in tensor_dict_val.items():
                tensor_dict_val[k] = v.reshape(-1, 1) if len(v.shape) == 1 else v
            tensor_dict_val = tensor_dict_val.filter_non_tensor_data()
        else:
            tensor_dict_val = None

        # setup criterion
        penalised = Penalty and s is not None and penalty_lambda != 0
        criterion = self.penalised(self.criterion, Penalty(**penalty_kwargs), penalty_lambda) if penalised else self.criterion
        tensor_dict.pop('s') if not penalised and 's' in tensor_dict.keys() else None

        # setup early-stopping
        early_stopping = EarlyStopping(
            **early_stopping if type(early_stopping) == dict else {}
        ) if validation and early_stopping else False

        # prepare batches
        train_loader = DataLoader(tensor_dict, batch_size=batch_size, shuffle=True, drop_last=True, collate_fn=lambda x: x)
        # train model
        self.model.train()
        total_batches = epochs * len(train_loader)
        with tqdm(total=total_batches, unit="batch") as pbar:
            for epoch in range(epochs):
                history_epoch= dict()
                for batch in train_loader:
                    inputs = batch.pop('X')
                    optimizer.zero_grad()

                    proba = self.model(inputs)
                    loss, batch_losses = criterion(proba, *batch.values())
                    loss.backward()
                    optimizer.step()

                    pbar.update(1)
                    for k, v in batch_losses.items():
                        v /= len(train_loader)
                        history_epoch[k] = v + history_epoch[k] if k in history_epoch.keys() else v

                # track validation scores, perform early stopping
                if validation and tensor_dict_val is not None:
                    val_score, evaluation = self.val_step(**tensor_dict_val)
                    history_epoch.update(evaluation)
                    # stop training if early stopping criteria are met
                    if early_stopping and early_stopping(self.model, epoch, val_score):
                        return

                self.history.append(history_epoch)
                pbar.set_postfix({'loss': self.history[-1]['Loss']})
        return

    def val_step(
            self,
            X: Tensor | ndarray,
            y: Tensor | ndarray,
            s: Optional[Tensor | ndarray] = None,
            sample_weight: Optional[Tensor] | ndarray = None,
            threshold: float = 0.5,
    ) -> (float, dict[str, float]):
        self.model.eval()
        val_proba = self.model(X).detach().numpy()
        val_label = val_proba >= threshold

        # calculate individual evaluation metrics
        acc = accuracy_score(y, val_label)
        roc_auc  = roc_auc_score(y, val_proba, sample_weight=sample_weight)
        pr_auc = average_precision_score(y, val_proba, sample_weight=sample_weight)
        dp = 0 if s is None else nan_to_num(demographic_parity_ratio(y, val_label, sensitive_features=s, sample_weight=sample_weight))
        eo = 0 if s is None else nan_to_num(equalized_odds_ratio(y, val_label, sensitive_features=s, sample_weight=sample_weight))

        # aggregate evaluation metrics
        val_score = 0.25 * (roc_auc + pr_auc + dp + eo)

        evaluation = {
            'Eval Accuracy': acc,
            'Eval ROC-AUC': roc_auc,
            'Eval PR-AUC': pr_auc,
            'Eval Demographic Parity': dp,
            'Eval Equalised Odds': eo,
            'Eval Score': val_score,
        }

        self.model.train()
        return val_score, evaluation

    def plot_history(self) -> None:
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

        fig.show()
        return

    def predict(
            self,
            X: Tensor | ndarray,
            threshold: float = 0.5,
    ) ->  ndarray:
        self.model.eval()
        with no_grad():
            inputs = Tensor(X).to(self.device).float()
            proba = self.model(inputs)
            preds = (proba >= threshold).float()
            return preds.detach().numpy().squeeze()

    def predict_proba(
            self,
            X: Tensor | ndarray,
    ) ->  ndarray:
        self.model.eval()
        with no_grad():
            inputs = Tensor(X).to(self.device).float()
            proba = self.model(inputs)
            proba = concat([proba - 1, proba], axis=1)
            return proba.detach().numpy()



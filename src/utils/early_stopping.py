from copy import deepcopy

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
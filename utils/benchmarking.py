from fairlearn.metrics import demographic_parity_ratio, equalized_odds_ratio
from numpy import ndarray
from pandas import DataFrame
from plotly.express import line_polar
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch import isnan, nanmedian, Tensor

def fill_na(X: Tensor):
    medians = nanmedian(X, dim=0).values
    nan_mask = isnan(X)
    X[nan_mask] = medians.expand_as(X)[nan_mask]
    return X

class Benchmarking:
    def __init__(self):
        self.evaluation = dict()
        self.results = dict()
        return

    def k_fold_validation(
        self,
        Model,
        model_name: str,
        ds_key : str,
        X: Tensor,
        y: Tensor,
        s: Tensor | None = None,
        n_splits : int = 5,
        seed: int = 123,
        model_kwargs : dict = {},
        fit_kwargs : dict = {},
    ):
        models = dict()
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for i, (train_index, val_index) in enumerate(skf.split(X, y)):
            X_train, y_train, s_train = X[train_index], y[train_index], s[train_index]
            X_val, y_val, s_val = X[val_index], y[val_index], s[val_index]

            X_train, X_val = [fill_na(X) for X in [X_train, X_val]]

            standard_scaler = StandardScaler()
            X_train = Tensor(standard_scaler.fit_transform(X_train))
            X_val = Tensor(standard_scaler.transform(X_val))

            train_model = Model(input_dim=X_train.shape[1], seed=seed, **model_kwargs)
            if 's' in train_model.fit.__code__.co_varnames:
               fit_kwargs['s'] = s_train
            train_model.fit(
                X = X_train,
                y = y_train,
                val_X = X_val,
                val_y = y_val,
                val_s = s_val,
                **fit_kwargs
            )
            fold_name = f'{model_name}-FOLD{i}'
            models[fold_name] = train_model

            proba_pred = train_model.predict(X_val, output_type='proba')
            y_pred = train_model.predict(X_val, output_type='labels', threshold=0.5)
            self.evaluate(
                ds_key,
                fold_name,
                y_val,
                s_val,
                y_pred,
                proba_pred,
            )

        # aggregate evaluation metrics of all folds
        res = DataFrame.from_dict(self.evaluation[ds_key]).T
        ind = res.index.str.startswith(f'{model_name}-FOLD')
        self.evaluation[ds_key][f'{model_name}'] = res[ind].mean().to_dict()

        # plot evaluation results of each fold and the average
        model_names = list(models.keys()) + [model_name, 'NN']
        fig = self.plot_polar(ds_key, models=model_names)
        fig.show()

        return models

    def evaluate(
            self,
            ds_key: str,
            model_name: str,
            y_test: Tensor | ndarray,
            s_test: Tensor | ndarray,
            y_pred: Tensor | ndarray,
            proba_pred: Tensor | ndarray,
    ):
        if ds_key not in self.evaluation.keys():
            self.evaluation[ds_key] = dict()

        self.evaluation[ds_key][model_name] = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'ROC-AUC': roc_auc_score(y_test, proba_pred),
            'PR-AUC': average_precision_score(y_test, proba_pred),
            'Demographic Parity': demographic_parity_ratio(y_test, y_pred, sensitive_features=s_test),
            'Equalized Odds': equalized_odds_ratio(y_test, y_pred, sensitive_features=s_test),
        }
        return

    def prepare_df(self):
        for ds_key in self.evaluation.keys():
            results_ds = DataFrame.from_dict(self.evaluation[ds_key])
            results_ds = results_ds.reset_index(names=['metric'])
            results_ds = results_ds.fillna(0)
            results_ds = results_ds.melt(id_vars=['metric'], var_name='model_name', value_name='value')
            results_ds = results_ds.reset_index(drop=True)
            self.results[ds_key] = results_ds
        return self.results

    def plot_polar(
            self,
            ds_key,
            models: list[str] = None,
            metrics: list[str] = None,
            start_angle: int = 72,
            **kwargs,
    ):

        self.prepare_df()

        # filter for specific models and metrics
        res = self.results[ds_key]
        res = res[res['metric'].isin(metrics)].copy() if metrics is not None else res
        res = res[res['model_name'].isin(models)].copy() if models is not None else res

        # round all metric values
        res['value'] = res['value'].round(2)

        # plot metrics on polar projection
        color_discrete_map = {
            'Naive': 'pink',
            'XGBoost': 'grey',
            'RFC': 'grey',
            'NN': 'grey',
        }
        line_dash_map = {
            'Naive': 'dash',
            'XGBoost': 'dash',
            'RFC': 'dash',
            'NN': 'dash',
            'fairNN-LEO': '0',
            'fairNN-ABPC': '0',
            'fairNN-MMD2': '0',
        }

        fig = line_polar(
            res,
            r='value',
            theta='metric',
            line_close=True,
            range_r=(0, 1),
            color='model_name',
            color_discrete_map=color_discrete_map,
            line_dash='model_name',
            line_dash_map=line_dash_map,
            start_angle=start_angle,
            title=f'Evaluation of Models - Dataset: {ds_key}',
            subtitle=f'*higher is better for all metrics',
            hover_name='model_name',
            **kwargs,
        )
        fig.update_layout(legend_title_text='Model Name')

        return fig
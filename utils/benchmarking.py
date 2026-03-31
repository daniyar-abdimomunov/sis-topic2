from aif360.datasets import BinaryLabelDataset
from fairlearn.metrics import demographic_parity_ratio, equalized_odds_ratio
import json
from numpy import nanmedian, nan_to_num, ndarray
from os import listdir, makedirs
from pandas import concat, DataFrame, ExcelWriter
from plotly.express import line_polar
from plotly.graph_objects import Figure
from re import findall
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from time import time
from torch import isnan, nanmedian as torch_nanmedian, Tensor
from typing import Any, Callable, Optional

from utils.fairness_algorithms import prepare_binary_label_dataset, reject_option_classification, reweighing

def fill_na(X: Tensor | ndarray ) -> Tensor | ndarray:
    """
    fill na values in a Tensor or ndarray
    """
    if type(X) == Tensor:
        medians = torch_nanmedian(X, dim=0).values
        nan_mask = isnan(X)
        X[nan_mask] = medians.expand_as(X)[nan_mask]
    elif type(X) == ndarray:
        X = nan_to_num(X, nan=nanmedian(X))
    return X

class Benchmarking:
    def __init__(
            self,
            dir: str = 'evaluation',
            **kwargs,
        ):
        makedirs(dir, exist_ok=True)
        self.dir = dir
        self.evaluation = dict()
        self.import_evaluation(self.dir, **kwargs)
        return

    def k_fold_validation(
        self,
        Model,
        model_name: str,
        ds_key: str,
        X: Tensor | ndarray,
        y: Tensor | ndarray,
        s: Optional[Tensor | ndarray] = None,
        n_splits: int = 4,
        seed: int = None,
        model_kwargs: dict = {},
        fit_kwargs: dict = {},
        pre_processing: tuple[(Callable[[tuple[BinaryLabelDataset]], tuple[BinaryLabelDataset]])] = (),
        post_processing: tuple[Callable[[BinaryLabelDataset], BinaryLabelDataset]] = (),
    ) -> dict[str, Any]:
        models = dict()
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for i, (train_index, val_index) in enumerate(skf.split(X, y)):
            # prepare train and validation folds
            X_train, y_train, s_train = X[train_index], y[train_index], s[train_index]
            X_val, y_val, s_val = X[val_index], y[val_index], s[val_index]

            # fill na
            X_train, X_val = [fill_na(X) for X in [X_train, X_val]]

            # scale data
            standard_scaler = StandardScaler()
            X_train = standard_scaler.fit_transform(X_train)
            X_val = standard_scaler.transform(X_val)

            # apply reweighing
            if reweighing in pre_processing:
                blc_dataset_train = prepare_binary_label_dataset(X_train, y_train, s_train)
                blc_dataset_train = reweighing(blc_dataset_train)
                fit_kwargs.update({'sample_weight': blc_dataset_train.instance_weights})

            # train model with fold data
            train_model = Model(input_dim=X_train.shape[1], seed=seed, **model_kwargs)
            train_model.fit(
                X = X_train,
                y = y_train,
                s = s_train,
                val_X = X_val,
                val_y = y_val,
                val_s = s_val,
                epochs=200,
                **fit_kwargs
            )
            fold_name = f'{model_name}-FOLD{i}'
            models[fold_name] = train_model

            #  evaluate trained model
            proba_pred = train_model.predict_proba(X_val)[:,[1]]
            y_pred = train_model.predict(X_val)
            if reject_option_classification in post_processing:
                blc_dataset_val = prepare_binary_label_dataset(X_val, y_val, s_val)
                blc_dataset_val, _ = reject_option_classification(blc_dataset_val, train_model)
                y_pred = blc_dataset_val.labels

            self.evaluate(
                ds_key,
                fold_name,
                y_val,
                s_val,
                y_pred,
                proba_pred,
            )
            self.save_evaluation(ds_key, fold_name)

        # aggregate evaluation metrics of all folds
        res = DataFrame.from_dict(self.evaluation[ds_key]).T
        ind = res.index.str.startswith(f'{model_name}-FOLD')
        self.evaluation[ds_key][f'{model_name}'] = res[ind].mean().to_dict()
        self.save_evaluation(ds_key, model_name)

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
    ) -> None:
        if ds_key not in self.evaluation.keys():
            self.evaluation[ds_key] = dict()

        self.evaluation[ds_key][model_name] = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'ROC-AUC': roc_auc_score(y_test, proba_pred),
            'PR-AUC': average_precision_score(y_test, proba_pred),
            'Demographic Parity': nan_to_num(demographic_parity_ratio(y_test, y_pred, sensitive_features=s_test)),
            'Equalized Odds': nan_to_num(equalized_odds_ratio(y_test, y_pred, sensitive_features=s_test)),
        }

        return

    def save_evaluation(
            self,
            ds_key:str,
            model_name: str,
            evaluation: dict = None
    ) -> None:
        """
        save evaluation of a given model as a .json file
        """
        evaluation = self.evaluation[ds_key][model_name] if evaluation is None else evaluation
        now = int(time())
        with open(f'{self.dir}/{ds_key}_{model_name}_{now}.json', 'w') as f:
            json.dump(evaluation, f)
        return

    def import_evaluation(
            self,
            dir: str = None,
            ds_key: str | list[str] = '',
            model_name: str | list[str] = ''
    ) -> None:
        """
        import evaluations from directory
        """
        dir = self.dir if dir is None else dir
        ds_key = [ds_key] if type(ds_key) is str else ds_key
        model_name = [model_name] if type(model_name) is str else model_name

        files = listdir(dir)
        files = [
            file for file in files
             if file.endswith('.json')
             and file.startswith(tuple(ds_key))
             and any(mn in file for mn in model_name)
        ]
        files.sort()

        for file in files:
            full_filename = "%s/%s" % (dir, file)
            ds_key, model_name, _ = findall('^([^_]+)_([^_]+)_([^_]+)$', file)[0]

            if ds_key not in self.evaluation.keys():
                self.evaluation[ds_key] = dict()

            with open(full_filename, 'r') as fi:
                self.evaluation[ds_key][model_name] = json.load(fi)
        return

    def save_xlsx(self) -> None:
        """
        export evaluations to Excel spreadsheet
        """
        df = self.prepare_df()
        now = int(time())
        with ExcelWriter(f'{self.dir}/evaluation_{now}.xlsx') as writer:
            for ds_key in df:
                df[ds_key].to_excel(
                    writer,
                    sheet_name=ds_key,
                    header=True,
                    index=True
                )
        return

    def evaluation_comparison(
            self,
            ds_key: str,
            baseline_model: str,
            evaluation_model: list[str] | str,
            switch_sign: bool = False,
    ):
        results = self.prepare_df()
        diffs = concat([results[ds_key].loc[[baseline_model]], results[ds_key].loc[evaluation_model]])
        diffs['agg'] = diffs.drop('Accuracy', axis=1).sum(axis=1)
        if switch_sign:
            evaluation_model, baseline_model = baseline_model, evaluation_model
        diffs[[f'Δ{metric}' for metric in diffs.columns]] = diffs.loc[evaluation_model] - diffs.loc[baseline_model]
        return diffs

    def prepare_df(self, format: str = 'wide') -> dict[str, DataFrame]:
        if format == 'wide':
            return self._prepare_wide_df()
        elif format == 'long':
            return self._prepare_long_df()
        else:
            raise Exception("format must be either: ['wide', 'long']")

    def _prepare_wide_df(self) -> dict[str, DataFrame]:
        dfs = dict()
        for ds_key in self.evaluation:
            dfs[ds_key] = DataFrame.from_dict(self.evaluation[ds_key]).T
        return dfs

    def _prepare_long_df(self) -> dict[str, DataFrame]:
        dfs = dict()
        for ds_key in self.evaluation.keys():
            df_ds = DataFrame.from_dict(self.evaluation[ds_key])
            df_ds = df_ds.reset_index(names=['metric'])
            df_ds = df_ds.fillna(0)
            df_ds = df_ds.melt(id_vars=['metric'], var_name='model_name', value_name='value')
            df_ds = df_ds.reset_index(drop=True)
            dfs[ds_key] = df_ds
        return dfs

    def plot_polar(
            self,
            ds_key,
            models: list[str] = None,
            metrics: list[str] = None,
            start_angle: int = 45,
            **kwargs,
    ) -> Figure:
        """
        plot evaluation metrics for given dataset and models on a polar projection
        """

        dfs = self.prepare_df(format='long')

        # filter for specific models and metrics
        res = dfs[ds_key]
        metrics = ['ROC-AUC', 'PR-AUC', 'Demographic Parity', 'Equalized Odds'] if metrics is None else metrics
        res = res[res['metric'].isin(metrics)].copy() if metrics is not None else res
        res = res[res['model_name'].isin(models)].copy() if models is not None else res

        # round all metric values
        res['value'] = res['value'].round(3)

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
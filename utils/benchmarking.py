from fairlearn.metrics import demographic_parity_ratio, equalized_odds_ratio
from numpy import ndarray
from pandas import DataFrame
from plotly.express import line_polar
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from torch import Tensor

class Benchmarking:
    def __init__(self):
        self.evaluation = dict()
        self.results = dict()
        return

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
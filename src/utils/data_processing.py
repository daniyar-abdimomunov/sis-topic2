from aif360.datasets import BinaryLabelDataset
from numpy import ndarray, nan_to_num, nanmedian
from pandas import DataFrame
from torch import isnan, nanmedian as torch_nanmedian, Tensor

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

def prepare_binary_label_dataset(
        X: ndarray,
        y: ndarray,
        s: ndarray,
) -> BinaryLabelDataset:
    X = DataFrame(X)
    X = X.fillna(X.median())
    X['y'] = y
    protected_attribute_name = [f's{i}' for i in range(s.shape[1])]
    X[protected_attribute_name] = s

    dataset = BinaryLabelDataset(
        df = X,
        label_names=['y'],
        protected_attribute_names=protected_attribute_name,
        favorable_label=1,
        unfavorable_label=0,
    )

    # remove protected attribute labels from features
    dataset.features = dataset.features[:, :-len(protected_attribute_name)]

    return dataset

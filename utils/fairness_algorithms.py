from aif360.algorithms.postprocessing.reject_option_classification import RejectOptionClassification
from aif360.algorithms.preprocessing.reweighing import Reweighing
from aif360.datasets import BinaryLabelDataset
from numpy import ndarray
from pandas import DataFrame
from sklearn.preprocessing import StandardScaler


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

def standard_scaling(
        *dataset: BinaryLabelDataset ,
) -> BinaryLabelDataset | tuple[BinaryLabelDataset]:
    # fit standard scaler
    standard_scaler = StandardScaler()
    standard_scaler.fit(dataset[0].features)

    new_dataset = tuple()
    for i, ds in enumerate(dataset):
        new_ds = ds.copy()
        new_ds.features = standard_scaler.transform(new_ds.features)
        new_dataset += (new_ds, )

    if len(new_dataset) == 1:
        return new_dataset[0]
    else:
        return new_dataset

def reweighing(
        *dataset: BinaryLabelDataset,
) -> BinaryLabelDataset | tuple[BinaryLabelDataset]:
    # define privileged and unprivileged groups
    unprivileged_groups = [{col: 1} for col in dataset[0].protected_attribute_names]
    privileged_groups = [{col: 0} for col in dataset[0].protected_attribute_names]

    # fit reweighing based on first dataset
    RW = Reweighing(unprivileged_groups=unprivileged_groups,
                    privileged_groups=privileged_groups)
    RW = RW.fit(dataset[0])

    if len(dataset) == 1:
        return RW.transform(dataset[0])
    else:
        return tuple((RW.transform(ds.copy()) for ds in dataset))

def reject_option_classification(
        dataset: BinaryLabelDataset,
        model,
        data: dict = None,
) -> (BinaryLabelDataset, dict):
    if data is None:
        data = {}

    dataset = dataset.copy()
    dataset_pred = dataset.copy()
    best_threshold = 0.5
    best_margin = 0
    # since RejectOptionClassification can only handle a single sensitive attribute, we iterate over each attribute to
    # find for which the ROC_margin is greatest
    for i in range(dataset.protected_attributes.shape[1]):

        _dataset = prepare_binary_label_dataset(
            dataset.features,
            dataset.labels,
            dataset.protected_attributes[:, i].reshape(-1,1)
        )

        unprivileged_groups = [{col: 1} for col in _dataset.protected_attribute_names]
        privileged_groups = [{col: 0} for col in _dataset.protected_attribute_names]

        _dataset_pred = _dataset.copy()
        _dataset_pred.scores = model.predict_proba(_dataset_pred.features)[:, [1]]

        ROC = RejectOptionClassification(
            unprivileged_groups=unprivileged_groups,
            privileged_groups=privileged_groups,
        )
        ROC.fit(_dataset, _dataset_pred)
        if ROC.ROC_margin > best_margin:
            best_margin = ROC.ROC_margin
            best_threshold = ROC.classification_threshold
            dataset_pred.labels = ROC.predict(_dataset_pred.copy()).labels
    data.update({'best_threshold': best_threshold})
    return dataset_pred, data

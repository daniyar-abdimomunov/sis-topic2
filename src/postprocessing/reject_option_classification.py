from aif360.algorithms.postprocessing.reject_option_classification import RejectOptionClassification
from aif360.datasets import BinaryLabelDataset

from src.utils.data_processing import prepare_binary_label_dataset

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
from aif360.algorithms.preprocessing.reweighing import Reweighing
from aif360.datasets import BinaryLabelDataset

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
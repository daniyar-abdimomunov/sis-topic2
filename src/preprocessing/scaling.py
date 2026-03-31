from aif360.datasets import BinaryLabelDataset
from sklearn.preprocessing import StandardScaler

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
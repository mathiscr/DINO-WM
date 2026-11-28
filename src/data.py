from torch.utils.data import DataLoader
from datasets.pusht_dset import load_pusht_slice_train_val
from datasets.img_transforms import default_transform


def build_loaders(batch_size=32):

    datasets, traj_dsets = load_pusht_slice_train_val(
        with_velocity=True,
        n_rollout=None,
        normalize_action=True,
        data_path="data/pusht_noise",
        split_ratio=0.9,
        transform=default_transform(img_size=224),
        num_hist=3,
        num_pred=1,
        frameskip=5,
    )

    train_loader = DataLoader(
        datasets["train"],
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
    )

    val_loader = DataLoader(
        datasets["valid"],
        batch_size=batch_size,
        shuffle=False,
        num_workers=1,
    )

    return train_loader, val_loader

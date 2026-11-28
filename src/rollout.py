import torch
from inference import load_world_model
from datasets.pusht_dset import load_pusht_slice_train_val
from datasets.img_transforms import default_transform


@torch.no_grad()
def rollout(predictor, action_encoder, z0, actions):
    """z0: (B, 1, N, 384) ; actions: (B, H, 10) normalisées -> (B, H, N, 384)"""
    z = z0
    a_emb = action_encoder(actions)  # (B, H, 16)
    for t in range(actions.shape[1]):
        start = max(0, t - 2)  # contexte de 3 frames max
        z_ctx = z[:, start : t + 1]
        B, T, N, D = z_ctx.shape
        a = a_emb[:, start : t + 1, None, :].expand(-1, -1, N, -1)
        x = torch.cat([z_ctx, a], dim=-1).reshape(B, T * N, -1)
        out = predictor(x).reshape(B, T, N, -1)
        z_next = out[:, -1:, :, :D]
        z = torch.cat([z, z_next], dim=1)
    return z[:, 1:]


if __name__ == "__main__":
    device = torch.device("cuda")
    enc, act_enc, pred = load_world_model("model.pth", device)

    _, trajs = load_pusht_slice_train_val(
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

    H = 5
    dset = trajs["valid"]
    idx = next(i for i in range(len(dset)) if dset.get_seq_length(i) >= 5 * H + 1)
    obs, act, _, _ = dset.get_frames(idx, range(5 * H + 1))
    imgs = obs["visual"][::5].to(device)  # (6, 3, 224, 224)
    actions = act[: 5 * H].reshape(1, H, 10).to(device)  # (1, 5, 10)
    with torch.no_grad():
        z_true = enc(imgs)[None]  # (1, 6, 256, 384)

    z_pred = rollout(pred, act_enc, z_true[:, :1], actions)

    for t in range(H):
        mse = (z_pred[:, t] - z_true[:, t + 1]).pow(2).mean().item()
        base = (z_true[:, 0] - z_true[:, t + 1]).pow(2).mean().item()
        print(f"pas {t + 1}: modèle {mse:.4f} | immobile {base:.4f}")

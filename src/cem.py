import torch
from inference import load_world_model
from rollout import rollout
from datasets.pusht_dset import load_pusht_slice_train_val
from datasets.img_transforms import default_transform


def cost(z_pred, z_goal):
    """z_pred: (B, H, N, D) ; z_goal: (N, D) -> (B,)"""
    return (z_pred[:, -1] - z_goal).pow(2).mean(dim=(1, 2))


@torch.no_grad()
def cem(predictor, action_encoder, z0, z_goal, H=5,
        n_samples=100, topk=10, n_iters=5, chunk=16):
    device = z0.device
    mu = torch.zeros(H, 10, device=device)
    std = torch.ones(H, 10, device=device)

    for it in range(n_iters):
        actions = mu + std * torch.randn(n_samples, H, 10, device=device)
        actions[0] = mu  # on teste aussi la moyenne courante

        costs = []
        for a in actions.split(chunk):  # par paquets, pour la mémoire GPU
            z_pred = rollout(predictor, action_encoder,
                             z0.expand(len(a), -1, -1, -1), a)
            costs.append(cost(z_pred, z_goal))
        costs = torch.cat(costs)

        idx = costs.topk(topk, largest=False).indices
        mu, std = actions[idx].mean(0), actions[idx].std(0)
        print(f"iter {it}: meilleur coût {costs.min().item():.4f}")

    return mu  # (H, 10), normalisées


if __name__ == "__main__":
    device = torch.device("cuda")
    enc, act_enc, pred = load_world_model("model.pth", device)

    _, trajs = load_pusht_slice_train_val(
        with_velocity=True, n_rollout=10, normalize_action=True,
        data_path="data/pusht_noise", split_ratio=0.9,
        transform=default_transform(img_size=224),
        num_hist=3, num_pred=1, frameskip=5,
    )

    H = 5
    dset = trajs["valid"]
    i = next(i for i in range(len(dset)) if dset.get_seq_length(i) >= 5 * H + 1)
    obs, _, _, _ = dset.get_frames(i, [0, 5 * H])  # départ et but

    with torch.no_grad():
        z = enc(obs["visual"].to(device))  # (2, 256, 384)

    best = cem(pred, act_enc, z[0][None, None], z[1], H=H)
    print("actions:", best.shape)

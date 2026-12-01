import torch
from torch.nn import functional as F
from tqdm import tqdm


def train_one_epoch(args, train_loader, visual_encoder, proprio_encoder, action_encoder, predictor, optimizer, epoch):
    proprio_encoder.train()
    action_encoder.train()
    predictor.train()

    for i, data in enumerate(tqdm(train_loader, desc=f"Epoch {epoch} Train")):
        obs, act, state = data

        vis = obs["visual"].to(args.device)
        prop = obs["proprio"].to(args.device)
        act = act.to(args.device)

        B, T, C, H, W = vis.size()

        # encoding the observations
        with torch.no_grad():
            patch_tokens = visual_encoder(vis.reshape(B * T, C, H, W)) # (B*T, 256, dino_dim)
        _, N, D = patch_tokens.size()
        z_vis = patch_tokens.reshape(B, T, N, D) # (B, T, 256, dino_dim)

        z_prop = proprio_encoder(prop)[:, :, None, :].expand(-1, -1, N, -1) # (B, T, N, 10)
        z_act = action_encoder(act)[:, :, None, :].expand(-1, -1, N, -1) # (B, T, N, 10)

        z = torch.cat([z_vis, z_prop, z_act], dim=-1) # (B, T, 256, dino_dim + prop_dim + act_dim)
        z = z[:, :-1]
        z = z.reshape(B, (T - 1) * N, -1)
        out = predictor(z).reshape(B, T - 1, N, -1)

        n_obs = D + z_prop.size(-1)
        target = torch.cat([z_vis[:, 1:], z_prop[:, 1:]], dim=-1).detach()   # detach important
        loss  = F.mse_loss(out[..., :n_obs], target)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        # with torch.no_grad():   # logging séparé
        #     l_vis  = F.mse_loss(out[..., :D],      target[..., :D])
        #     l_prop = F.mse_loss(out[..., D:n_obs], target[..., D:])

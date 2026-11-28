import torch
from torch.nn import functional as F
from tqdm import tqdm


def train_one_epoch(args, train_loader, visual_encoder, action_encoder, predictor, optimizer):
    action_encoder.train()
    predictor.train()

    for i, data in enumerate(tqdm(train_loader, desc=f"Epoch {args.num_epochs} Train")):
        obs, act, state = data

        observations = obs["visual"].to(args.device)
        actions = act.to(args.device)

        B, T, C, H, W = observations.size()

        # encoding the observations
        observations = observations.reshape(B * T, C, H, W)
        with torch.no_grad():
            patch_tokens = visual_encoder(observations) # (B*T, 256, dino_dim)
            _, n_patches, dino_dim = patch_tokens.size()
        encoded_observations = patch_tokens.reshape(B, T, n_patches, dino_dim) # (B, T, 256, dino_dim)

        # linking with actions and proprio
        actions = action_encoder(actions)  # (B, T, action_dim)
        action_dim = actions.size()[-1]
        actions = actions[:, :, None, :].expand(-1, -1, n_patches, -1)

        x = encoded_observations[:, :-1, :, :]
        actions = actions[:, :-1, :, :]

        x = torch.cat([x, actions], dim=-1)
        x = x.reshape(B, (T - 1) * n_patches, dino_dim + action_dim)

        # feeding the vit
        out = predictor(x)
        # out (B, T*n_patch, dim)
        out = out.reshape(B, (T - 1), n_patches, dino_dim + action_dim)
        out = out[:, :, :, :dino_dim]  # we only care about the visual aspect

        # calculation of the loss
        target = encoded_observations[:, 1:, :, :]
        loss = F.mse_loss(out, target)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if i % 2:
            break

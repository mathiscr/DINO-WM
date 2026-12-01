import argparse
import torch
from data import build_loaders
from models.dinov2 import DinoV2Encoder
from models.action_encoder import ActionFF
from models.predictor import predictor_vit
from engine import train_one_epoch


def get_args_parser():
    parser = argparse.ArgumentParser(description="Training script")

    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)

    parser.add_argument("--lr_proprio", type=float, default=5e-4)
    parser.add_argument("--lr_action", type=float, default=5e-4)
    parser.add_argument("--lr_predictor", type=float, default=5e-5)

    return parser


def main(args):
    assert torch.cuda.is_available(), "CUDA is not available. Please run on a machine with a compatible NVIDIA GPU."

    # --- reproducibility ---
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    # --- device (on mettra ici le ddpm si besoin) ---
    args.device = torch.device("cuda")

    # --- load data ---
    train_loader, val_loader = build_loaders(batch_size=args.batch_size)

    # --- initialize models ---
    visual_encoder = DinoV2Encoder(name="dinov2_vits14", feature_key="x_norm_patchtokens").to(args.device)
    visual_encoder.eval()
    for p in visual_encoder.parameters():
        p.requires_grad = False

    proprio_encoder = ActionFF(4, 10).to(args.device)
    action_encoder = ActionFF(10, 10).to(args.device)
    predictor = predictor_vit().to(args.device)

    print(f"Parameter count of visual_encoder : {sum(p.numel() for p in visual_encoder.parameters()) / 1e6:.4f}M")
    print(f"Parameter count of proprio_encoder : {sum(p.numel() for p in proprio_encoder.parameters()) / 1e6:.4f}M")
    print(f"Parameter count of action_encoder : {sum(p.numel() for p in action_encoder.parameters()) / 1e6:.4f}M")
    print(f"Parameter count of predictor : {sum(p.numel() for p in predictor.parameters()) / 1e6:.4f}M")

    # ---- optimizer ---
    optimizer = torch.optim.AdamW([
        {'params': proprio_encoder.parameters(), 'lr': args.lr_proprio},
        {'params': action_encoder.parameters(), 'lr': args.lr_action},
        {'params': predictor.parameters(), 'lr': args.lr_predictor},
    ])

    # --- training loop ---
    for epoch in range(args.num_epochs):
        train_one_epoch(args, train_loader, visual_encoder, proprio_encoder, action_encoder, predictor, optimizer, epoch)

    torch.save({
        "proprio_encoder": proprio_encoder.state_dict(),
        "action_encoder": action_encoder.state_dict(),
        "predictor": predictor.state_dict(),
    }, "checkpoint.pth")


if __name__ == "__main__":
    parser = get_args_parser()
    args = parser.parse_args()
    main(args)

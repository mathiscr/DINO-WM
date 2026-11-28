import torch
from models.dinov2 import DinoV2Encoder
from models.action_encoder import ActionFF
from models.predictor import predictor_vit


def load_world_model(path, device):
    visual_encoder = DinoV2Encoder(
        name="dinov2_vits14", feature_key="x_norm_patchtokens"
    ).to(device)
    action_encoder = ActionFF(2 * 5, 16).to(device)
    predictor = predictor_vit().to(device)

    ckpt = torch.load(path, map_location=device)
    action_encoder.load_state_dict(ckpt["action_encoder"])
    predictor.load_state_dict(ckpt["predictor"])

    for m in (visual_encoder, action_encoder, predictor):
        m.eval()
        m.requires_grad_(False)

    return visual_encoder, action_encoder, predictor


if __name__ == "__main__":
    device = torch.device("cuda")
    load_world_model("model.pth", device)
    print("OK")

import os
os.environ["SDL_VIDEODRIVER"] = "dummy"

import random
import torch

from inference import load_world_model
from cem import cem
from pusht_env.pusht_wrapper import PushTWrapper
from datasets.pusht_dset import load_pusht_slice_train_val, ACTION_MEAN, ACTION_STD
from datasets.img_transforms import default_transform

H, N_EVALS = 5, 5
T = 5 * H  # 25 pas d'environnement
device = torch.device("cuda")
random.seed(0)
torch.manual_seed(0)

enc, act_enc, pred = load_world_model("model.pth", device)
transform = default_transform(img_size=224)
_, trajs = load_pusht_slice_train_val(
    with_velocity=True, n_rollout=10, normalize_action=True,
    data_path="data/pusht_noise", split_ratio=0.9,
    transform=transform, num_hist=3, num_pred=1, frameskip=5,
)
dset = trajs["valid"]
env = PushTWrapper(with_velocity=True, with_target=True)


@torch.no_grad()
def encode(img):  # image du simulateur (H, W, 3), valeurs 0-255
    x = torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255.0
    return enc(transform(x[None]).to(device))[0]  # (256, 384)


valid = [i for i in range(len(dset)) if dset.get_seq_length(i) > T]
successes = []

for k in range(N_EVALS):
    # 1. la tâche : départ et but atteignable en 25 pas
    i = random.choice(valid)
    off = random.randint(0, dset.get_seq_length(i) - T - 1)
    _, act, state, info = dset.get_frames(i, range(off, off + T + 1))
    env.update_env(info)
    s0 = state[0].numpy()
    gt = (act[:T] * ACTION_STD + ACTION_MEAN).numpy()
    obses, states = env.rollout(k, s0, gt)
    goal_state = states[-1]

    # 2. planification
    z0 = encode(obses["visual"][0])
    zg = encode(obses["visual"][-1])
    best = cem(pred, act_enc, z0[None, None], zg, H=H)

    # 3. exécution réelle
    actions = (best.cpu().reshape(-1, 2) * ACTION_STD + ACTION_MEAN).numpy()
    _, new_states = env.rollout(k, s0, actions)
    res = env.eval_state(goal_state, new_states[-1])
    idle = env.eval_state(goal_state, s0)  # référence : ne rien faire

    successes.append(res["success"])
    print(f"tâche {k}: succès={res['success']} "
          f"dist={res['state_dist']:.1f} (immobile {idle['state_dist']:.1f})")

print(f"taux de succès : {sum(successes) / N_EVALS:.2f}")

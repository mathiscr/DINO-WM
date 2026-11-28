import os
os.environ["SDL_VIDEODRIVER"] = "dummy"  # serveur sans écran

import numpy as np
from pusht_env.pusht_wrapper import PushTWrapper
from datasets.pusht_dset import load_pusht_slice_train_val, ACTION_MEAN, ACTION_STD
from datasets.img_transforms import default_transform

_, trajs = load_pusht_slice_train_val(
    with_velocity=True, n_rollout=10, normalize_action=True,
    data_path="data/pusht_noise", split_ratio=0.9,
    transform=default_transform(img_size=224),
    num_hist=3, num_pred=1, frameskip=5,
)
dset = trajs["valid"]
i = next(i for i in range(len(dset)) if dset.get_seq_length(i) >= 26)
_, act, state, info = dset.get_frames(i, range(26))

env = PushTWrapper(with_velocity=True, with_target=True)
env.update_env(info)

actions = (act[:25] * ACTION_STD + ACTION_MEAN).numpy()
obses, states = env.rollout(0, state[0].numpy(), actions)

print("image:", obses["visual"].shape)
print("simulé :", np.round(states[-1], 1))
print("dataset:", np.round(state[25].numpy(), 1))
print(env.eval_state(state[25].numpy(), states[-1]))

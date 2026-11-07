import os

import numpy as np
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
torch.set_num_threads(1)
np.random.seed(0)
torch.manual_seed(0)

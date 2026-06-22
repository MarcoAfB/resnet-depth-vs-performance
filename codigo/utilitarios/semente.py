import os
import random

import numpy as np
import torch


def definirSemente(semente):
    random.seed(semente)
    os.environ['PYTHONHASHSEED'] = str(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    torch.cuda.manual_seed(semente)
    torch.cuda.manual_seed_all(semente)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

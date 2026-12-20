# SPDX-License-Identifier: LicenseRef-MITNC-1.0
import torch


def gpu(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def npy(x):
    return x.detach().cpu().numpy()

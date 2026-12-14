
import numpy as np
import scipy.sparse as sp
import torch

from pfohl_fl_dp import (
    make_private,
    train_epoch_dp,
    DEVICE,
    DELTA
)

# Synthetic data only
X = sp.csr_matrix(
    np.zeros((32, 10), dtype=np.float32)
)

y = np.zeros(32, dtype=np.float32)

hp = {
    "lr": 0.01,
    "batch": 4,
    "hidden": 0
}

pe, model, opt, loader = make_private(
    d=10,
    hp=hp,
    X=X,
    y=y,
    nm=1.0,
    clip=1.0,
    seed=0
)

before = [
    p.detach().clone()
    for p in model.parameters()
]

# Deliberately construct an empty batch
empty_x = torch.empty((0, 10))
empty_y = torch.empty((0,))

# Test the corrected training function
train_epoch_dp(
    model,
    opt,
    [(empty_x, empty_y)]
)

steps = sum(
    history[2]
    for history in pe.accountant.history
)

assert steps == 1, "Accountant did not record the step"

assert all(
    torch.isfinite(p).all().item()
    for p in model.parameters()
), "Non-finite model parameters"

changed = any(
    not torch.equal(old, new.detach())
    for old, new in zip(before, model.parameters())
)

assert changed, "No parameter update detected"

print("Empty batch test PASSED")
print("Accounted steps:", steps)
print("Epsilon:", pe.get_epsilon(DELTA))

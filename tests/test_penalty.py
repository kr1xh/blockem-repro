import sys
import torch
import torch.nn.functional as F
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "src"))
from penalty import block_penalty

def original(Ht, Hb, enc, kp, kn, mask):  # copy of 10b_train_with_blocking.py:132-214
    B, T, d = Ht.shape
    zt = enc(Ht.reshape(B*T, d)).reshape(B, T, -1)
    with torch.no_grad():
        zb = enc(Hb.reshape(B*T, d)).reshape(B, T, -1)
    pen = torch.tensor(0.0)
    mf = mask.float()
    for idx, sgn in ((kp, 1), (kn, -1)):
        if len(idx):
            i = torch.tensor(idx)
            diff = sgn * (zt[:, :, i] - zb[:, :, i])
            p = (F.relu(diff) ** 2).sum(-1)
            pen = pen + (p * mf).sum() / (mf.sum() + 1e-8)
    return pen

torch.manual_seed(0)
d, m = 64, 500
lin = torch.nn.Linear(d, m)
enc = lambda x: F.relu(lin(x))
kp, kn = [3, 17, 400, 21], [5, 99, 250]
Ht = torch.randn(4, 12, d, requires_grad=True)
Hb = Ht.detach() + 0.5 * torch.randn(4, 12, d)
mask = torch.rand(4, 12) > 0.4
a = original(Ht, Hb, enc, kp, kn, mask)
ga, = torch.autograd.grad(a, Ht)
idx = torch.tensor(kp + kn)
b_ = block_penalty(Ht, Hb, lin.weight[idx].detach(), lin.bias[idx].detach(), kp, kn, mask)
gb, = torch.autograd.grad(b_, Ht)
print("orig", a.item(), "sliced", b_.item())
assert torch.allclose(a, b_, rtol=1e-5, atol=1e-7)
assert torch.allclose(ga, gb, rtol=1e-4, atol=1e-8)
assert a.item() > 0
# empty-K edge
assert block_penalty(Ht, Hb, lin.weight[:0], lin.bias[:0], [], [], mask).item() == 0
print("OK: value and grad match")

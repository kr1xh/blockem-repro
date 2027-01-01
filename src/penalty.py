import torch
import torch.nn.functional as F


def block_penalty(H_theta, H_base, W, b, k_pos, k_neg, token_mask):
    """Sliced fp32 L_block. W,b: SAE encoder rows for K=[k_pos+k_neg] only (fp32)."""
    ht = H_theta.float()
    hb = H_base.float()
    zt = F.relu(ht @ W.T + b)
    with torch.no_grad():
        zb = F.relu(hb @ W.T + b)
    n = len(k_pos)
    m = token_mask.float()
    pen = ht.new_zeros(())
    if n:
        pen = pen + ((F.relu(zt[..., :n] - zb[..., :n]) ** 2).sum(-1) * m).sum() / (m.sum() + 1e-8)
    if len(k_neg):
        pen = pen + ((F.relu(zb[..., n:] - zt[..., n:]) ** 2).sum(-1) * m).sum() / (m.sum() + 1e-8)
    return pen

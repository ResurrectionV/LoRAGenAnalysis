"""LoRAGen stage-1 VAE, schema generalised from (q, v) to an arbitrary module list."""

import os, sys, torch, torch.nn as nn

sys.path.insert(0, os.environ.get("LORAGEN_REPO", "LoRAGen"))  # upstream repo, for MoEHead
from stage1.modules.lora_modules import MoEHead


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class LoRAVAE(nn.Module):
    def __init__(
        self,
        shapes,
        rank,
        num_layers,
        latent=64,
        enc_hidden=128,
        dec_hidden=256,
        experts=4,
        top_k=1,
        tau=1.5,
    ):
        super().__init__()
        self.mods = list(shapes)
        self.shapes = shapes
        self.r = rank
        self.L = num_layers
        self.latent = latent
        self.encA = nn.ModuleDict(
            {
                str(d): mlp(d * rank, enc_hidden, 2 * latent)
                for d in sorted({s[0] for s in shapes.values()})
            }
        )
        self.encB = nn.ModuleDict(
            {m: mlp(shapes[m][1] * rank, enc_hidden, 2 * latent) for m in self.mods}
        )
        self.decA = nn.ModuleDict(
            {
                m: MoEHead(2 * latent, rank * shapes[m][0], experts, top_k, dec_hidden, False, tau)
                for m in self.mods
            }
        )
        self.decB = nn.ModuleDict(
            {
                m: MoEHead(2 * latent, shapes[m][1] * rank, experts, top_k, dec_hidden, False, tau)
                for m in self.mods
            }
        )
        self.N = 2 * len(self.mods) * num_layers
        self.module_id_embedding = nn.Embedding(self.N, latent)
        self.last_aux = None

    def set_tau(self, tau):
        for h in list(self.decA.values()) + list(self.decB.values()):
            h.set_tau(tau)

    def encode(
        self, w
    ):  # w[m] = (A [B,L,r,in], B [B,L,out,r]) -> moments [B, N, 2*latent], token order: layer-major, then module, then (A,B)
        out = []
        for m in self.mods:
            A, Bm = w[m]
            b, L = A.shape[:2]
            out.append(self.encA[str(self.shapes[m][0])](A.reshape(b * L, -1)).view(b, L, -1))
            out.append(self.encB[m](Bm.reshape(b * L, -1)).view(b, L, -1))
        return torch.stack(out, dim=2).reshape(b, self.N, 2 * self.latent)

    def decode(self, z):  # z [B, N, latent]
        b = z.size(0)
        K = 2 * len(self.mods)
        ids = torch.arange(self.N, device=z.device).unsqueeze(0).expand(b, -1)
        zin = torch.cat([z, self.module_id_embedding(ids)], -1).view(b, self.L, K, -1)
        out, aux = {}, 0.0
        for i, m in enumerate(self.mods):
            ya, a1, _ = self.decA[m](zin[:, :, 2 * i])
            yb, a2, _ = self.decB[m](zin[:, :, 2 * i + 1])
            aux = aux + a1 + a2
            out[m] = (
                ya.view(b, self.L, self.r, self.shapes[m][0]),
                yb.view(b, self.L, self.shapes[m][1], self.r),
            )
        self.last_aux = aux
        return out

    def forward(self, w, sample=True):
        mom = self.encode(w)
        mu, logvar = mom.chunk(2, -1)
        logvar = logvar.clamp(-30.0, 20.0)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if sample else mu
        kl = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).sum(-1).mean()
        return self.decode(z), mu, kl


# ---- weight-space losses on dW = B A (never materialised) ----
def _gram(A1, B1, A2, B2):  # <B1A1, B2A2>_F = sum((B1^T B2) * (A1 A2^T)), all [.., r, r]
    return ((B1.transpose(-1, -2) @ B2) * (A1 @ A2.transpose(-1, -2))).sum((-1, -2))


def dir_loss(pa, pb, ga, gb, eps=1e-12):
    num = _gram(pa, pb, ga, gb)
    den = _gram(pa, pb, pa, pb).clamp_min(eps).sqrt() * _gram(ga, gb, ga, gb).clamp_min(eps).sqrt()
    return (1.0 - num / den).mean()


def svals(A, B):  # singular values of BA via reduced QR (release: _qr_svd_vals)
    _, RA = torch.linalg.qr(A.transpose(-1, -2).float(), mode="reduced")
    _, RB = torch.linalg.qr(B.float(), mode="reduced")
    return torch.linalg.svdvals(RB @ RA.transpose(-1, -2))


def spec_loss(pa, pb, ga, gb, keep=0.85):
    with torch.no_grad():
        Sg = svals(ga, gb)
        e = Sg**2
        ratio = e.cumsum(-1) / e.sum(-1, keepdim=True).clamp_min(1e-12)
        k = int(((ratio >= keep).to(torch.int64).argmax(-1) + 1).max().item())
        k = max(1, k)
        om = Sg[..., :k] / Sg[..., :k].sum(-1, keepdim=True).clamp_min(1e-12)
    Sp = svals(pa, pb)
    return (om * (Sp[..., :k] - Sg[..., :k]).abs()).mean()

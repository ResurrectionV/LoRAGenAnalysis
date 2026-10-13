import math, torch, torch.nn as nn, torch.nn.functional as F


class Denoiser(
    nn.Module
):  # same computation as release LoRATransformer (aux bank = ones, kept for fidelity)
    def __init__(s, C, L, d=64, N=4, d_cond=1024, dropout=0.1):
        super().__init__()
        s.L = L
        s.d = d
        s.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(d_model=d, nhead=8, dropout=dropout, batch_first=True)
                for _ in range(N)
            ]
        )
        s.emb = nn.Linear(C, d)
        s.out = nn.Linear(d, C)
        s.cond = nn.Linear(d_cond, d)
        s.aux = nn.Linear(d_cond, d)
        s.time = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        s.q = nn.Sequential(nn.Linear(d, d), nn.Tanh())
        pe = torch.zeros(L, d)
        pos = torch.arange(L).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        s.register_buffer("pe", pe)

    def temb(s, t):
        h = s.d // 2
        f = torch.exp(torch.arange(h, device=t.device) * -(math.log(10000) / (h - 1)))
        e = t[:, None].float() * f[None]
        return s.time(torch.cat([e.sin(), e.cos()], -1))

    def forward(s, x, t, c):  # x [B, C, L]
        h = s.emb(x.permute(0, 2, 1))
        kv = torch.cat([s.cond(c).unsqueeze(2), s.aux(torch.ones_like(c)).unsqueeze(2)], 2)
        w = F.softmax(torch.bmm(s.q(h), kv), 2)
        blended = torch.bmm(w, kv.transpose(1, 2))
        e = h + s.temb(t).unsqueeze(1) + s.pe.unsqueeze(0)
        for l in s.layers:
            e = l(e + blended)
        return s.out(e).permute(0, 2, 1)

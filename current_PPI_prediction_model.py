import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .resnet import ResNet
from triangle_multiplicative_module import TriangleMultiplicativeModule

# =========================
# Utility
# =========================

def symmetricize(x):
    # x: [B, C, L, L] or [B, L, L]
    if x.dim() == 4:
        return 0.5 * (x + x.transpose(-1, -2))
    elif x.dim() == 3:
        return 0.5 * (x + x.transpose(-1, -2))
    else:
        raise ValueError("symmetricize expects 3D or 4D tensor.")

def expectation_from_logits(logits, bin_centers):
    """
    logits: [B, K, L, L]
    bin_centers: [K] (tensor)
    returns E[d]: [B, L, L]
    """
    probs = F.softmax(logits, dim=1)
    return (probs * bin_centers.view(1, -1, 1, 1)).sum(dim=1)

# =========================
# Encoders & Blocks
# =========================

class GroupNorm2d(nn.GroupNorm):
    def __init__(self, num_channels, num_groups=8, eps=1e-6, affine=True):
        super().__init__(num_groups, num_channels, eps=eps, affine=affine)

class ResidueEncoder1D(nn.Module):
    """Project 1D features (one-body + ESM) to a unified seq channel dimension (Cs)."""
    def __init__(self, one_dim, esm_dim, Cs):
        super().__init__()
        self.lin_one = nn.Conv1d(one_dim, Cs//2, 1)
        self.lin_esm = nn.Conv1d(esm_dim, Cs//2, 1)
        self.ln = nn.LayerNorm(Cs)

    def forward(self, f1d, esm3, detach_esm=True):
        # f1d: [B, C1, L], esm3: [B, Cesm, L]
        if detach_esm:
            esm3 = esm3.detach()
        x = torch.cat([F.elu(self.lin_one(f1d)), F.elu(self.lin_esm(esm3))], dim=1)  # [B, Cs, L]
        x = x.transpose(1, 2)  # [B, L, Cs]
        return self.ln(x)

class PairEncoder2D(nn.Module):
    """Project raw 2D pair features to Cp channels."""
    def __init__(self, in_pair, Cp):
        super().__init__()
        self.proj = nn.Conv2d(in_pair, Cp, 1)
        self.gn = GroupNorm2d(Cp)

    def forward(self, f2d):
        # f2d: [B, Cpair, L, L]
        x = F.elu(self.proj(f2d))
        return F.elu(self.gn(x))

# -------------------------
# Relative position encoding on pair grid
# -------------------------
def make_relpos_ids(L, device, buckets=(0,1,2,3,4,5,6,8,12,20,9999)):
    """Return [L,L] long ids, bucketized |i-j|."""
    i = torch.arange(L, device=device).view(L, 1)
    j = torch.arange(L, device=device).view(1, L)
    d = (i - j).abs()
    edges = list(buckets)
    ids = torch.zeros_like(d)
    last = 0
    for b in edges:
        ids[(d >= last) & (d <= b)] = last
        last = b + 1
    uniq = sorted(set([0] + edges))
    id_map = {v: k for k, v in enumerate(uniq)}
    out = torch.zeros_like(ids)
    for v, k in id_map.items():
        out[ids == v] = k
    return out.long(), len(uniq)

class PairRelPosEmbed(nn.Module):
    def __init__(self, num_buckets, Cp_small=16, Cp_out=128, use_axes=True):
        super().__init__()
        self.emb = nn.Embedding(num_buckets, Cp_small)
        self.use_axes = use_axes
        in_ch = Cp_small
        if use_axes:
            in_ch += 2
        self.proj = nn.Conv2d(in_ch, Cp_out, 1)
        self.gn = GroupNorm2d(Cp_out)

    def forward(self, L, device):
        rel_ids, _ = make_relpos_ids(L, device)
        x = self.emb(rel_ids)                   # [L,L,Cs]
        x = x.permute(2,0,1).unsqueeze(0)       # [1,Cs,L,L]
        if self.use_axes:
            axes_i = torch.linspace(0, 1, steps=L, device=device).view(1,1,L,1).expand(1,1,L,L)
            axes_j = torch.linspace(0, 1, steps=L, device=device).view(1,1,1,L).expand(1,1,L,L)
            x = torch.cat([x, axes_i, axes_j], dim=1)
        x = F.elu(self.proj(x))
        return F.elu(self.gn(x))                # [1, Cp_out, L, L]

# -------------------------
# Seq<->Pair interaction
# -------------------------

class Seq2PairInject(nn.Module):
    """
    Lightweight seq->pair injection:
    two linear projections on i/j axes then broadcast-add into pair map.
    """
    def __init__(self, Cs, Cp, dropout=0.0):
        super().__init__()
        self.proj_i = nn.Conv1d(Cs, Cp, 1)
        self.proj_j = nn.Conv1d(Cs, Cp, 1)
        self.gn = GroupNorm2d(Cp)
        self.drop = nn.Dropout(dropout)

    def forward(self, s, p):
        # s: [B, L, Cs], p: [B, Cp, L, L]
        si = F.elu(self.proj_i(s.transpose(1, 2)))   # [B, Cp, L]
        sj = F.elu(self.proj_j(s.transpose(1, 2)))   # [B, Cp, L]
        upd = si.unsqueeze(-1).expand(-1, -1, -1, s.size(1)) + \
              sj.unsqueeze(-2).expand(-1, -1, s.size(1), -1)  # [B, Cp, L, L]
        return F.elu(self.gn(p + self.drop(upd)))

class Seq2PairCrossAttn2Keys(nn.Module):
    """True 2-key cross attention: for each (i,j) attend only to tokens i and j (O(L^2))."""
    def __init__(self, Cs, Cp, heads=4, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.dk = Cp // heads
        self.scale = self.dk ** -0.5
        self.q_proj = nn.Conv2d(Cp, Cp, 1)
        self.k_proj = nn.Linear(Cs, Cp)
        self.v_proj = nn.Linear(Cs, Cp)
        self.out_proj = nn.Conv2d(Cp, Cp, 1)
        self.gn = GroupNorm2d(Cp)
        self.drop = nn.Dropout(dropout)

    def forward(self, s, p):
        # s: [B, L, Cs], p: [B, Cp, L, L]
        B, Cp, L, _ = p.shape
        H, d = self.heads, self.dk

        # Q from pair grid
        q = self.q_proj(p).view(B, H, d, L, L).permute(0,1,3,4,2)     # [B,H,L,L,d]

        # K,V from seq tokens
        k = self.k_proj(s).view(B, L, H, d).transpose(1, 2)           # [B,H,L,d]
        v = self.v_proj(s).view(B, L, H, d).transpose(1, 2)           # [B,H,L,d]

        # gather i/j tokens for each (i,j)
        k_i = k.unsqueeze(-2).expand(B, H, L, L, d)                    # [B,H,L,L,d]
        k_j = k.unsqueeze(-3).expand(B, H, L, L, d)                    # [B,H,L,L,d]
        v_i = v.unsqueeze(-2).expand(B, H, L, L, d)
        v_j = v.unsqueeze(-3).expand(B, H, L, L, d)

        # stack keys along a size-2 axis
        k2 = torch.stack([k_i, k_j], dim=-2)                           # [B,H,L,L,2,d]
        v2 = torch.stack([v_i, v_j], dim=-2)                           # [B,H,L,L,2,d]

        # attention over the 2 keys only
        attn_logits = (q.unsqueeze(-2) * self.scale * k2).sum(dim=-1)  # [B,H,L,L,2]
        attn = attn_logits.softmax(dim=-1)                             # [B,H,L,L,2]

        # weighted sum of the two values
        out = (attn.unsqueeze(-1) * v2).sum(dim=-2)                    # [B,H,L,L,d]

        # concat heads -> [B,Cp,L,L]
        out = out.permute(0,1,4,2,3).contiguous().view(B, Cp, L, L)
        out = self.out_proj(out)
        return F.elu(self.gn(p + self.drop(out)))

class Seq2PairCrossAttnLocal(nn.Module):
    """Cross-modal attention with local windows around i and j (keys per (i,j) ~ 2*(2w+1))."""
    def __init__(self, Cs, Cp, heads=4, dropout=0.1, window_size=8):
        super().__init__()
        self.heads = heads
        self.dk = Cp // heads
        self.scale = self.dk ** -0.5
        self.q_proj = nn.Conv2d(Cp, Cp, 1)
        self.k_proj = nn.Linear(Cs, Cp)
        self.v_proj = nn.Linear(Cs, Cp)
        self.out_proj = nn.Conv2d(Cp, Cp, 1)
        self.gn = GroupNorm2d(Cp)
        self.drop = nn.Dropout(dropout)
        self.window_size = int(window_size)

    def forward(self, s, p):
        # s: [B, L, Cs], p: [B, Cp, L, L]
        B, Cp, L, _ = p.shape
        H, d, w = self.heads, self.dk, self.window_size
        device = s.device

        # Q from pair grid
        q = self.q_proj(p).view(B, H, d, L, L).permute(0,1,3,4,2)     # [B,H,L,L,d]

        # K,V from seq tokens
        k = self.k_proj(s).view(B, L, H, d).transpose(1, 2)           # [B,H,L,d]
        v = self.v_proj(s).view(B, L, H, d).transpose(1, 2)           # [B,H,L,d]

        # build index windows around i and j
        offs = torch.arange(-w, w+1, device=device)                   # [2w+1]
        base = torch.arange(L, device=device)                          # [L]
        win = (base.view(L,1) + offs.view(1,-1)).clamp_(0, L-1)       # [L,2w+1]

        # k_i/v_i for i axis; k_j/v_j for j axis
        k_i = k[:, :, win, :]               # [B,H,L,2w+1,d]
        v_i = v[:, :, win, :]
        k_j = k[:, :, win, :]               # [B,H,L,2w+1,d]
        v_j = v[:, :, win, :]

        # expand along complementary axis
        k_i = k_i.unsqueeze(3).expand(B,H,L,L,2*w+1,d)   # [B,H,L,L,K,d]
        v_i = v_i.unsqueeze(3).expand(B,H,L,L,2*w+1,d)
        k_j = k_j.unsqueeze(2).expand(B,H,L,L,2*w+1,d)
        v_j = v_j.unsqueeze(2).expand(B,H,L,L,2*w+1,d)

        # concat windows -> keys of size Ktot = 2*(2w+1)
        k_win = torch.cat([k_i, k_j], dim=4)             # [B,H,L,L,Ktot,d]
        v_win = torch.cat([v_i, v_j], dim=4)             # [B,H,L,L,Ktot,d]

        # attention logits over Ktot keys
        attn_logits = (q.unsqueeze(4) * self.scale * k_win).sum(dim=-1)   # [B,H,L,L,Ktot]
        attn = attn_logits.softmax(dim=-1)
        out = (attn.unsqueeze(-1) * v_win).sum(dim=4)                      # [B,H,L,L,d]

        # concat heads -> [B,Cp,L,L]
        out = out.permute(0,1,4,2,3).contiguous().view(B, Cp, L, L)
        out = self.out_proj(out)
        return F.elu(self.gn(p + self.drop(out)))

class Pair2SeqPooling(nn.Module):
    """Aggregate pair features back to sequence via row/col mean and fuse."""
    def __init__(self, Cp, Cs):
        super().__init__()
        self.lin = nn.Linear(2*Cp, Cs)
        self.ln = nn.LayerNorm(Cs)

    def forward(self, p, s):
        # p: [B, Cp, L, L], s:[B, L, Cs]
        row = p.mean(dim=3).transpose(1, 2)  # [B, L, Cp]
        col = p.mean(dim=2).transpose(1, 2)  # [B, L, Cp]
        upd = torch.cat([row, col], dim=-1)
        s = s + self.ln(F.gelu(self.lin(upd)))
        return s

class SeqSelfAttn1D(nn.Module):
    def __init__(self, Cs, heads=4, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(Cs, heads, batch_first=True, dropout=dropout)
        self.ff = nn.Sequential(nn.Linear(Cs, 4*Cs), nn.GELU(), nn.Dropout(dropout), nn.Linear(4*Cs, Cs))
        self.ln1 = nn.LayerNorm(Cs)
        self.ln2 = nn.LayerNorm(Cs)

    def forward(self, s):
        h,_ = self.attn(self.ln1(s), self.ln1(s), self.ln1(s), need_weights=False)
        s = s + h
        s = s + self.ff(self.ln2(s))
        return s

class TriangleStack(nn.Module):
    """Outgoing + Ingoing with normalization; expects channel-last then returns channel-first.
       (Optionally applies a spatial mask to keep only cross-chain region active.)
    """
    def __init__(self, Cp, tri_hidden=128):
        super().__init__()
        self.tri_out = TriangleMultiplicativeModule(dim=Cp, hidden_dim=tri_hidden, mix='outgoing')
        self.tri_in  = TriangleMultiplicativeModule(dim=Cp, hidden_dim=tri_hidden, mix='ingoing')
        self.gn = GroupNorm2d(Cp)

    def forward(self, p, active_mask=None):
        # p: [B, Cp, L, L], active_mask: [B, L, L] (optional, 1 keeps)
        x = p.permute(0, 2, 3, 1).contiguous()  # [B, L, L, Cp]
        x = x + self.tri_out(x)
        x = x + self.tri_in(x)
        x = x.permute(0, 3, 1, 2).contiguous()  # [B, Cp, L, L]
        if active_mask is not None:
            x = x * active_mask.unsqueeze(1).float()
        return F.elu(self.gn(x))

class PLMBlock(nn.Module):
    """Two-stream interaction block: triangle -> relpos -> seq->pair -> pair->seq -> seq self-attn."""
    def __init__(self, Cp, Cs, tri_hidden=128, dropout=0.1,
                 use_cross_attn=True, two_key=False, window_size=0, use_relpos=False):
        super().__init__()
        self.tri = TriangleStack(Cp, tri_hidden=tri_hidden)
        self.use_cross_attn = use_cross_attn
        self.two_key = two_key
        self.window_size = int(window_size)
        self.inject = Seq2PairInject(Cs, Cp, dropout=dropout)
        self.cross2 = Seq2PairCrossAttn2Keys(Cs, Cp, heads=4, dropout=dropout)
        self.cross_local = Seq2PairCrossAttnLocal(Cs, Cp, heads=4, dropout=dropout, window_size=self.window_size)
        self.p2s = Pair2SeqPooling(Cp, Cs)
        self.ssa = SeqSelfAttn1D(Cs, heads=4, dropout=dropout)
        self.use_relpos = use_relpos
        if use_relpos:
            self.relpos = PairRelPosEmbed(num_buckets=11, Cp_small=16, Cp_out=Cp, use_axes=True)

    def forward(self, s, p, active_mask=None):
        B, Cp, L, _ = p.shape
        if self.use_relpos:
            p = p + self.relpos(L, p.device)
        p = self.tri(p, active_mask=active_mask)

        if self.use_cross_attn:
            if self.window_size > 0 and not self.two_key:
                p = self.cross_local(s, p)
            else:
                p = self.cross2(s, p)
        else:
            p = self.inject(s, p)

        s = self.p2s(p, s)
        s = self.ssa(s)
        return s, p

# =========================
# Optimized Model v3
# =========================

class myModel(nn.Module):
    """
    Upgraded version:
    - Pair relative position embedding (|i-j| buckets + axes)
    - Cross-modal seq->pair: two-key attention by default; optional local-window attention
    - Dropout in attention/FFN for regularization
    - Optional active_mask to restrict triangle/pair updates to cross-chain region
    - Returns raw logits; use masked losses provided below
    """
    def __init__(
        self,
        onebody_size=28,
        twobody_size=164,
        num_channel=128,
        num_plm_blocks=4,
        dist_bins=39,
        detach_esm=True,
        tri_hidden=128,
        use_cross_attn=True,
        two_key=False,
        window_size=8,
        dropout=0.1,
    ):
        super().__init__()
        Cp = num_channel
        Cs = num_channel

        self.detach_esm = detach_esm

        # encoders
        self.seq_enc  = ResidueEncoder1D(onebody_size, 1536, Cs)
        self.pair_enc = PairEncoder2D(twobody_size, Cp)

        # plm backbone
        self.blocks = nn.ModuleList([
            PLMBlock(
                Cp, Cs, tri_hidden=tri_hidden, dropout=dropout,
                use_cross_attn=use_cross_attn, two_key=two_key,
                window_size=window_size, use_relpos=True
            )
            for _ in range(num_plm_blocks)
        ])

        # heads
        self.dist_resnet = ResNet(num_channel, 1, "dist_resnet", inorm=False, initial_projection=True, extra_blocks=True)
        self.conv2d_dist = nn.Conv2d(num_channel, dist_bins, 1, padding=0, bias=True)

        self.contact_resnet = ResNet(num_channel, 1, "contact_resnet", inorm=False, initial_projection=True, extra_blocks=True)
        self.conv2d_contact = nn.Conv2d(num_channel, 1, 1, padding=0, bias=True)

        self.cls_distr_resnet = ResNet(num_channel, 1, "cls_distr_resnet", inorm=False, initial_projection=True, extra_blocks=True)
        self.conv2d_cls_distr = nn.Conv2d(num_channel, 4, 1, padding=0, bias=True)

        # sensible init
        with torch.no_grad():
            self.conv2d_contact.bias.data.fill_(-2.0)
            if self.conv2d_dist.bias.numel() > 0:
                self.conv2d_dist.bias.data[-1] = 0.5

    def forward(self, f1d, f2d, esm3, cross_mask=None):
        """
        f1d: [B, C1, L]
        f2d: [B, C2, L, L]
        esm3: [B, 1536, L]
        cross_mask (optional): [B, L, L] boolean/float, True for cross-chain entries to be emphasized.
        """
        B = f1d.size(0)
        L = f1d.size(-1)
        assert f2d.size(-1) == L and f2d.size(-2) == L, "L mismatch between f1d and f2d"
        assert esm3.size(-1) == L, "L mismatch for ESM features"

        # encoders
        s = self.seq_enc(f1d, esm3, detach_esm=self.detach_esm)     # [B, L, Cs]
        p = self.pair_enc(f2d)                                         # [B, Cp, L, L]

        active_mask = None
        if cross_mask is not None:
            active_mask = cross_mask.float()

        # backbone
        for blk in self.blocks:
            s, p = blk(s, p, active_mask=active_mask)

        # heads
        trunk = p  # [B, Cp, L, L]

        out_dist = F.elu(self.dist_resnet(trunk))
        distogram_logits = self.conv2d_dist(out_dist)
        distogram_logits = symmetricize(distogram_logits)

        out_cont = F.elu(self.contact_resnet(trunk))
        contact_logits = self.conv2d_contact(out_cont)[:, 0, :, :]
        contact_logits = symmetricize(contact_logits)

        out_cls = F.elu(self.cls_distr_resnet(trunk))
        cls_distr_logits = self.conv2d_cls_distr(out_cls)
        cls_distr_logits = symmetricize(cls_distr_logits)

        return distogram_logits, contact_logits, cls_distr_logits


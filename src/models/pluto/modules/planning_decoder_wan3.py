# -*- coding: utf-8 -*-
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# 你工程里已有的模块
from ..layers.embedding import PointsEncoder
from ..layers.fourier_embedding import FourierEmbedding
from ..layers.mlp_layer import MLPLayer


# ===========================
#         Utils
# ===========================
def masked_mean(x: Tensor, mask: Tensor, dim: int, keepdim: bool = False) -> Tensor:
    w = mask.float()
    num = (x * w).sum(dim=dim, keepdim=keepdim)
    den = w.sum(dim=dim, keepdim=keepdim).clamp_min(1.0)
    return num / den

def masked_std(x: Tensor, mask: Tensor, dim: int, keepdim: bool = False, eps: float = 1e-6) -> Tensor:
    mu = masked_mean(x, mask, dim=dim, keepdim=True)
    var = masked_mean((x - mu) ** 2, mask, dim=dim, keepdim=True)
    std = torch.sqrt(var + eps)
    return std if keepdim else std.squeeze(dim)

def build_sinusoidal_pe(T: int, dim: int, device=None) -> Tensor:
    """返回 (1, T, dim) 的 sin-cos 位置编码"""
    pe = torch.zeros(T, dim, device=device)
    position = torch.arange(0, T, device=device).float().unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, device=device).float() * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)  # (1, T, dim)


# ===========================
#     Curvature Processor
# ===========================
class CurvatureProcessor(nn.Module):
    """
    从中心线位置/朝向估计 κ = Δθ/Δs ，做掩码前向填充 + 1D 平滑（可学习尺度）
    额外返回弧长累计 s_cum 用于按弧长抽样逐步曲率 κ_t
    """
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.smooth = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)
        with torch.no_grad():
            self.smooth.weight.fill_(1.0 / kernel_size)
        self.smooth.weight.requires_grad = False  # 用均值滤波，稳定可靠
        self.beta = nn.Parameter(torch.tensor(1.0))   # 门控温度
        self.c = nn.Parameter(torch.tensor(2.0))      # tanh 缩放，避免饱和
        self.eps = 1e-6

    def forward(self, r_pos: Tensor, r_ori: Tensor, r_valid: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        r_pos:   (B, R, P, 2)
        r_ori:   (B, R, P)        朝向（弧度）
        r_valid: (B, R, P)  bool
        return:
            kappa         : (B, R, P)
            kappa_smooth  : (B, R, P)
            kappa_gate    : (B, R, 1)  路线级门（零均值标准化后 × beta）
            s_cum         : (B, R, P)  累计弧长
        """
        B, R, P = r_ori.shape
        device = r_ori.device

        # Δθ（wrap 到 [-π, π]）
        dtheta = torch.atan2(
            torch.sin(r_ori[..., 1:] - r_ori[..., :-1]),
            torch.cos(r_ori[..., 1:] - r_ori[..., :-1]),
        )  # (B, R, P-1)

        # Δs（物理弧长）
        dp = r_pos[..., 1:, :] - r_pos[..., :-1, :]         # (B,R,P-1,2)
        ds = dp.norm(dim=-1).clamp_min(1e-3)                # (B,R,P-1)

        # κ = dθ/ds，并在首点 pad 0
        kappa = dtheta / ds                                  # (B,R,P-1)
        kappa = F.pad(kappa, (1, 0))                         # (B,R,P)

        # 累计弧长 s_cum
        s_cum = torch.zeros(B, R, P, device=device, dtype=r_ori.dtype)
        s_cum[..., 1:] = torch.cumsum(ds, dim=-1)

        # 掩码前向填充无效点
        kappa_ff = kappa.clone()
        valid = r_valid.clone()
        kappa_ff[..., 1:] = torch.where(valid[..., 1:], kappa_ff[..., 1:], kappa_ff[..., :-1])

        # 1D 平滑
        curv = kappa_ff.reshape(B * R, 1, P)
        curv = self.smooth(curv).reshape(B, R, P)

        # 有界化（保留符号）
        kappa_smooth = torch.tanh(curv / self.c.clamp_min(0.5))

        # 路线级统计
        mu = masked_mean(kappa_smooth, r_valid, dim=-1, keepdim=True)  # (B,R,1)
        sg = masked_std(kappa_smooth, r_valid, dim=-1, keepdim=True)   # (B,R,1)

        # 零均值标准化 + 温度
        kappa_gate = (mu - mu.detach().mean(dim=1, keepdim=True)) / sg.detach().clamp_min(1e-3)
        kappa_gate = self.beta * kappa_gate  # (B,R,1)

        return kappa, kappa_smooth, kappa_gate, s_cum


# ===========================
#   Bias Multi-Head Attention
#   （支持 logits 级 attn_bias）
# ===========================
class BiasMultiheadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, batch_first: bool = True):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.batch_first = batch_first
        self.dropout = dropout

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(
        self,
        query: Tensor,            # (B, Lq, D) if batch_first
        key: Tensor,              # (B, Lk, D)
        value: Tensor,            # (B, Lk, D)
        key_padding_mask: Optional[Tensor] = None,   # (B, Lk) bool
        attn_bias: Optional[Tensor] = None,          # (B, Lq, Lk) additive bias to logits
    ) -> Tensor:
        if not self.batch_first:
            query, key, value = query.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1)

        B, Lq, D = query.shape
        Lk = key.shape[1]
        H = self.num_heads
        Dh = self.head_dim

        q = self.q_proj(query).reshape(B, Lq, H, Dh).transpose(1, 2)  # (B,H,Lq,Dh)
        k = self.k_proj(key).reshape(B, Lk, H, Dh).transpose(1, 2)    # (B,H,Lk,Dh)
        v = self.v_proj(value).reshape(B, Lk, H, Dh).transpose(1, 2)  # (B,H,Lk,Dh)

        q = q.reshape(B * H, Lq, Dh)
        k = k.reshape(B * H, Lk, Dh)
        v = v.reshape(B * H, Lk, Dh)

        # 组合 additive mask（key padding）
        mask_sum = None
        if key_padding_mask is not None:
            # True 表示无效 → 加 -inf
            kp = key_padding_mask  # (B, Lk)
            # 扩展到 (B*H, Lq, Lk)
            kp_exp = kp.unsqueeze(1).unsqueeze(1).expand(B, 1, Lq, Lk)  # (B,1,Lq,Lk)
            kp_exp = kp_exp.repeat_interleave(H, dim=0).reshape(B * H, Lq, Lk)
            mask_k = torch.zeros(B * H, Lq, Lk, device=query.device, dtype=q.dtype)
            mask_k = mask_k.masked_fill(kp_exp, float("-inf"))
            mask_sum = mask_k

        # logits 级曲率偏置
        if attn_bias is not None:
            # 支持 (B, Lq, Lk) 或 (1, Lq, Lk)
            if attn_bias.dim() == 3:
                ab = attn_bias.repeat_interleave(H, dim=0)  # (B*H, Lq, Lk)
            else:
                raise ValueError("attn_bias must be (B, Lq, Lk)")
            mask_sum = ab if mask_sum is None else (mask_sum + ab)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask_sum,           # additive bias
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False
        )  # (B*H, Lq, Dh)

        out = out.reshape(B, H, Lq, Dh).transpose(1, 2).reshape(B, Lq, D)
        out = self.out_proj(out)
        return out


# ===========================
#       Decoder Layer
# ===========================
class DecoderLayer(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: int, dropout: float):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads

        self.r2r_attn = BiasMultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.m2m_attn = BiasMultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = BiasMultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim),
        )

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.norm4 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

        # 曲率 → logits 偏置强度（可学习）
        self.gamma_r2r = nn.Parameter(torch.tensor(4.0))
        self.beta_r2r  = nn.Parameter(torch.tensor(1.0))
        self.gamma_m2m = nn.Parameter(torch.tensor(1.0))
        self.beta_m2m  = nn.Parameter(torch.tensor(0.5))

        # 模式门控（用于 m2m 偏置）
        self.mode_gate = nn.Sequential(
            nn.Linear(dim + 1, dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 2, 1),
        )

    def _build_r2r_bias(self, kappa_gate: Tensor, M: int) -> Tensor:
        """(B,R,1) → (B*M, R, R) 的 logits 偏置"""
        B, R, _ = kappa_gate.shape
        kg = kappa_gate.squeeze(-1)                             # (B,R)
        diff = kg.unsqueeze(-1) - kg.unsqueeze(-2)              # (B,R,R)
        sim = torch.exp(- self.gamma_r2r.clamp_min(1e-3) * diff.pow(2))
        bias = self.beta_r2r * torch.log(sim.clamp_min(1e-6))   # (B,R,R)
        bias = bias.unsqueeze(1).repeat(1, M, 1, 1).reshape(B * M, R, R)
        return bias

    def _build_m2m_bias(self, mg: Tensor) -> Tensor:
        """mg: (B*R, M) → (B*R, M, M) 的 logits 偏置"""
        BR, M = mg.shape
        diff = mg.unsqueeze(-1) - mg.unsqueeze(-2)               # (BR,M,M)
        sim  = torch.exp(- self.gamma_m2m.clamp_min(1e-3) * diff.pow(2))
        bias = self.beta_m2m * torch.log(sim.clamp_min(1e-6))    # (BR,M,M)
        return bias

    def forward(
        self,
        tgt: Tensor,                            # (B, R, M, D)
        memory: Tensor,                         # (B, N_mem, D)
        tgt_key_padding_mask: Optional[Tensor] = None,     # (B, R)
        memory_key_padding_mask: Optional[Tensor] = None,  # (B, N_mem)
        m_pos: Optional[Tensor] = None,         # (1, M, D)
        kappa_gate: Optional[Tensor] = None,    # (B, R, 1)
    ) -> Tensor:
        B, R, M, D = tgt.shape

        # ===== r2r self-attn（沿 R）=====
        x = tgt.transpose(1, 2).reshape(B * M, R, D)  # (B*M, R, D)
        x_ln = self.norm1(x)
        attn_bias_r2r = self._build_r2r_bias(kappa_gate, M) if kappa_gate is not None else None
        attn_out = self.r2r_attn(
            x_ln, x_ln, x_ln,
            key_padding_mask=tgt_key_padding_mask.repeat_interleave(M, dim=0) if tgt_key_padding_mask is not None else None,
            attn_bias=attn_bias_r2r
        )
        x = x + self.dropout(attn_out)

        # ===== m2m self-attn（沿 M）=====
        x_rm = x.reshape(B, M, R, D).transpose(1, 2).reshape(B * R, M, D)  # (B*R, M, D)
        x_rm_ln = self.norm2(x_rm)
        mg = None
        if (m_pos is not None) and (kappa_gate is not None):
            # 由 (m_pos, kappa_gate) 生成模式门值（零均值）
            kappa_r = kappa_gate.reshape(B * R, 1).expand(B * R, M).unsqueeze(-1)  # (B*R,M,1)
            mpos = m_pos.expand(B * R, -1, -1)                                     # (B*R,M,D)
            mg = self.mode_gate(torch.cat([mpos, kappa_r], dim=-1)).squeeze(-1)    # (B*R,M)
            mg = mg - mg.mean(dim=1, keepdim=True)                                 # 零均值
        attn_bias_m2m = self._build_m2m_bias(mg) if mg is not None else None

        qkv_base = x_rm_ln + (m_pos.expand(B * R, -1, -1) if m_pos is not None else 0.0)
        attn_out_m = self.m2m_attn(
            qkv_base, qkv_base, x_rm_ln,
            attn_bias=attn_bias_m2m
        )
        x_rm = x_rm + self.dropout(attn_out_m)
        x = x_rm.reshape(B, R, M, D)

        # ===== cross-attn（R*M ↔ memory）=====
        x_flat = x.view(B, R * M, D)
        x_flat_ln = self.norm3(x_flat)
        attn_out_c = self.cross_attn(
            x_flat_ln, memory, memory,
            key_padding_mask=memory_key_padding_mask
        )
        x_flat = x_flat + self.dropout(attn_out_c)

        # ===== FFN =====
        y = self.ffn(self.norm4(x_flat))
        x_flat = x_flat + self.dropout(y)
        return x_flat.reshape(B, R, M, D)


# ===========================
#     Planning Decoder
# ===========================
class PlanningDecoder(nn.Module):
    """
    关键改动：
      - PointsEncoder 输入增加曲率通道（7 → Δx,Δy, vx,vy, cosθ,sinθ, κ）
      - r_pos_emb 从 3 维增至 4 维（起点 κ0）
      - 逐步 κ_t 抽样 + 逐步 head（每步 2 维）
      - r2r/m2m 引入 logits 级曲率偏置
    """
    def __init__(
        self,
        num_mode: int,
        decoder_depth: int,
        dim: int,
        num_heads: int,
        mlp_ratio: int,
        dropout: float,
        future_steps: int,
        cat_x: bool = False,
        normalize_yaw: bool = True,
    ):
        super().__init__()
        self.num_mode = num_mode
        self.future_steps = future_steps
        self.cat_x = cat_x
        self.normalize_yaw = normalize_yaw

        self.decoder_blocks = nn.ModuleList([
            DecoderLayer(dim, num_heads, mlp_ratio, dropout)
            for _ in range(decoder_depth)
        ])

        # 参考线编码 & 位置编码
        self.r_encoder = PointsEncoder(7, dim)     # + 曲率通道
        self.r_pos_emb = FourierEmbedding(4, dim, 64)  # (x0,y0,θ0, κ0)

        # 查询构造
        self.q_proj = nn.Linear(2 * dim, dim)
        self.m_emb = nn.Parameter(torch.Tensor(1, 1, num_mode, dim))
        self.m_pos = nn.Parameter(torch.Tensor(1, num_mode, dim))

        # 曲率处理
        self.curv_proc = CurvatureProcessor(kernel_size=7)

        # 逐步 head（每步 2 维）
        self.step_pe_dim = dim // 4
        self.loc_head = MLPLayer(dim + self.step_pe_dim + 1, 2 * dim, 2)
        self.yaw_head = MLPLayer(dim + self.step_pe_dim + 1, 2 * dim, 2)
        self.vel_head = MLPLayer(dim + self.step_pe_dim + 1, 2 * dim, 2)

        # 模式权重（对弯道敏感）
        self.pi_head = MLPLayer(dim + 1, dim, 1)

        nn.init.normal_(self.m_emb, mean=0.0, std=0.01)
        nn.init.normal_(self.m_pos, mean=0.0, std=0.01)

    # ---- 按弧长抽样逐步 κ_t ----
    @staticmethod
    def _sample_kappa_per_step(s_cum: Tensor, kappa_smooth: Tensor, r_valid: Tensor, T: int) -> Tensor:
        """
        s_cum:        (B,R,P)
        kappa_smooth: (B,R,P)
        r_valid:      (B,R,P) bool
        return: kappa_seq (B,R,T,1)
        """
        B, R, P = s_cum.shape
        device = s_cum.device
        # 每条线有效长度
        s_max = torch.where(r_valid, s_cum, torch.zeros_like(s_cum)).amax(dim=-1)  # (B,R)
        # 均匀弧长抽样 T 个点
        t = torch.linspace(0.0, 1.0, T, device=device).view(1, 1, T)
        s_query = t * s_max.unsqueeze(-1)  # (B,R,T)

        # 线性插值
        s_exp = s_cum.unsqueeze(-1).expand(B, R, P, T)           # (B,R,P,T)
        idx = torch.sum((s_exp <= s_query.unsqueeze(2)), dim=2) - 1
        idx = idx.clamp(0, P - 2)

        gather = lambda a, i: a.gather(dim=-1, index=i)
        s0 = gather(s_cum, idx)
        s1 = gather(s_cum, idx + 1)
        k0 = gather(kappa_smooth, idx)
        k1 = gather(kappa_smooth, idx + 1)

        w = ((s_query - s0) / (s1 - s0 + 1e-6)).clamp(0, 1)
        kq = (1 - w) * k0 + w * k1
        return kq.unsqueeze(-1)  # (B,R,T,1)

    def forward(self, data: dict, enc_data: dict):
        """
        data['reference_line'] 包含：
            position:   (B,R,P,2)
            vector:     (B,R,P,2)
            orientation:(B,R,P)
            valid_mask: (B,R,P) bool
        enc_data:
            enc_emb:               (B, N_mem, D)
            enc_key_padding_mask:  (B, N_mem) bool
        """
        enc_emb = enc_data["enc_emb"]
        enc_key_padding_mask = enc_data["enc_key_padding_mask"]  # (B, N_mem)

        r_pos = data["reference_line"]["position"]      # (B,R,P,2)
        r_vec = data["reference_line"]["vector"]        # (B,R,P,2)
        r_ori = data["reference_line"]["orientation"]   # (B,R,P)
        r_valid = data["reference_line"]["valid_mask"]  # (B,R,P) bool
        r_key_mask = ~r_valid.any(-1)                   # (B,R)
        B, R, P, _ = r_pos.shape
        D = enc_emb.shape[-1]

        # === 曲率处理 ===
        kappa, kappa_smooth, kappa_gate, s_cum = self.curv_proc(r_pos, r_ori, r_valid)  # (B,R,P),(B,R,P),(B,R,1),(B,R,P)

        # === 参考线 per-point 特征（含 κ） ===
        r_feat = torch.cat([
            r_pos - r_pos[..., 0:1, :],                       # Δx, Δy（相对首点）
            r_vec,                                            # vx, vy
            torch.stack([r_ori.cos(), r_ori.sin()], dim=-1),  # cosθ, sinθ
            kappa_smooth.unsqueeze(-1),                       # κ
        ], dim=-1)  # (B,R,P,7)

        r_feat = r_feat.reshape(B * R, P, -1)
        r_valid_flat = r_valid.view(B * R, P)
        r_emb = self.r_encoder(r_feat, r_valid_flat).view(B, R, -1)  # (B,R,D)

        # === 起点位置编码（加 κ0） ===
        r_pos_emb = torch.cat([r_pos[:, :, 0], r_ori[:, :, 0, None], kappa_smooth[:, :, 0, None]], dim=-1)  # (B,R,4)
        r_emb = r_emb + self.r_pos_emb(r_pos_emb)  # (B,R,D)

        # === (R,M) 查询 ===
        r_emb_rm = r_emb.unsqueeze(2).repeat(1, 1, self.num_mode, 1)   # (B,R,M,D)
        m_emb = self.m_emb.repeat(B, R, 1, 1)                          # (B,R,M,D)
        q = self.q_proj(torch.cat([r_emb_rm, m_emb], dim=-1))          # (B,R,M,D)

        # === 解码器堆叠（曲率门用于 logits 偏置） ===
        for blk in self.decoder_blocks:
            q = blk(
                q, enc_emb,
                tgt_key_padding_mask=r_key_mask,
                memory_key_padding_mask=enc_key_padding_mask,
                m_pos=self.m_pos,
                kappa_gate=kappa_gate,
            )
            # 数值稳定性断言
            assert torch.isfinite(q).all(), "Decoder produced NaN/Inf."

        # === 逐步 κ_t & 步位置编码 ===
        kappa_seq = self._sample_kappa_per_step(s_cum, kappa_smooth, r_valid, self.future_steps)  # (B,R,T,1)
        kappa_seq = kappa_seq.unsqueeze(2).repeat(1, 1, self.num_mode, 1, 1)                      # (B,R,M,T,1)

        step_pe = build_sinusoidal_pe(self.future_steps, self.step_pe_dim, device=q.device)        # (1,T,Ps)
        step_pe = step_pe.view(1, 1, 1, self.future_steps, self.step_pe_dim).repeat(B, R, self.num_mode, 1, 1)

        # === 逐步 head ===
        qT = q.unsqueeze(3).repeat(1, 1, 1, self.future_steps, 1)                                  # (B,R,M,T,D)
        qT = torch.cat([qT, step_pe, kappa_seq], dim=-1)                                           # (B,R,M,T,D+Ps+1)

        loc = self.loc_head(qT)  # (B,R,M,T,2)
        yaw = self.yaw_head(qT)  # (B,R,M,T,2)  约定 [cos, sin]
        vel = self.vel_head(qT)  # (B,R,M,T,2)

        if self.normalize_yaw:
            # 单位化 yaw 的 [cos, sin]
            yaw_norm = (yaw.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-6)).sqrt()
            yaw = yaw / yaw_norm

        # === 模式权重（对弯道敏感） ===
        pi = self.pi_head(torch.cat([q, kappa_gate.unsqueeze(2).repeat(1, 1, self.num_mode, 1)], dim=-1)).squeeze(-1)  # (B,R,M)

        traj = torch.cat([loc, yaw, vel], dim=-1)  # (B,R,M,T,6)
        return traj, pi

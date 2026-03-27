# modules/planning_decoder.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional
from ..layers.embedding import PointsEncoder
from ..layers.fourier_embedding import FourierEmbedding
from ..layers.mlp_layer import MLPLayer

# ===== 工具函数：掩码统计 =====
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

# ===== 曲率处理模块 =====
class CurvatureProcessor(nn.Module):
    def __init__(self, kernel_size=5):
        super().__init__()
        self.smooth = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)
        nn.init.constant_(self.smooth.weight, 1.0 / kernel_size)
        self.beta = nn.Parameter(torch.tensor(1.0))
    def forward(self, r_pos: Tensor, r_ori: Tensor, r_valid: Tensor):
        bs, R, P = r_ori.shape
        dtheta = torch.atan2(
            torch.sin(r_ori[..., 1:] - r_ori[..., :-1]),
            torch.cos(r_ori[..., 1:] - r_ori[..., :-1]),
        )
        dp = r_pos[..., 1:, :] - r_pos[..., :-1, :]
        ds = dp.norm(dim=-1).clamp_min(1e-2)
        kappa = dtheta / ds
        kappa = F.pad(kappa, (1, 0))
        kappa_ff = kappa.clone()
        kappa_ff[..., 1:] = torch.where(r_valid[..., 1:], kappa_ff[..., 1:], kappa_ff[..., :-1])
        curv = self.smooth(kappa_ff.reshape(bs * R, 1, P)).reshape(bs, R, P)
        kappa_smooth = torch.tanh(curv / 1.0)
        dkappa = kappa_smooth[..., 1:] - kappa_smooth[..., :-1]
        kappa2 = dkappa / ds
        kappa2 = F.pad(kappa2, (1, 0))
        kappa2_ff = kappa2.clone()
        kappa2_ff[..., 1:] = torch.where(r_valid[..., 1:], kappa2_ff[..., 1:], kappa2_ff[..., :-1])
        curv2 = self.smooth(kappa2_ff.reshape(bs * R, 1, P)).reshape(bs, R, P)
        kappa2_smooth = torch.tanh(curv2 / 1.0)
        kappa_mean = masked_mean(kappa_smooth, r_valid, dim=-1, keepdim=True)
        kappa_std = masked_std(kappa_smooth, r_valid, dim=-1, keepdim=True)
        kappa_gate = self.beta * kappa_mean
        return kappa_smooth, kappa2_smooth, kappa_gate, kappa_mean, kappa_std

# ===== 解码器层 =====
class DecoderLayer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, dropout):
        super().__init__()
        self.dim = dim
        self.r2r_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.m2m_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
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
        self.curv_to_q = nn.Linear(1, dim)
        self.curv_to_crossq = nn.Linear(1, dim)
    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        m_pos: Optional[Tensor] = None,
        kappa_gate: Optional[Tensor] = None,
    ):
        bs, R, M, D = tgt.shape
        x = tgt.transpose(1, 2).reshape(bs * M, R, D)
        x_ln = self.norm1(x)
        if kappa_gate is not None:
            q_bias = self.curv_to_q(kappa_gate).squeeze(-1)
            q_mod = x_ln + q_bias.unsqueeze(1).repeat(1, M, 1, 1).reshape(bs * M, R, D)
        else:
            q_mod = x_ln
        attn_out = self.r2r_attn(
            q_mod, x_ln, x_ln,
            key_padding_mask=tgt_key_padding_mask.repeat_interleave(M, dim=0) if tgt_key_padding_mask is not None else None
        )[0]
        x = x + self.dropout(attn_out)
        x_rm = x.reshape(bs, M, R, D).transpose(1, 2).reshape(bs * R, M, D)
        x_rm_ln = self.norm2(x_rm)
        attn_out_m, _ = self.m2m_attn(
            x_rm_ln + m_pos,
            x_rm_ln + m_pos,
            x_rm_ln
        )
        x_rm = x_rm + self.dropout(attn_out_m)
        x = x_rm.reshape(bs, R, M, D)
        x_flat = x.view(bs, R * M, D)
        x_flat_ln = self.norm3(x_flat)
        if kappa_gate is not None:
            q_bias_cross = self.curv_to_crossq(kappa_gate).squeeze(-1).repeat_interleave(M, dim=1)
            q_cross = x_flat_ln + q_bias_cross
        else:
            q_cross = x_flat_ln
        attn_out_c = self.cross_attn(
            q_cross, memory, memory,
            key_padding_mask=memory_key_padding_mask
        )[0]
        x_flat = x_flat + self.dropout(attn_out_c)
        y = self.ffn(self.norm4(x_flat))
        x_flat = x_flat + self.dropout(y)
        return x_flat.reshape(bs, R, M, D)

# ===== 规划解码器：接收 SACR 信号 =====
class PlanningDecoder(nn.Module):
    def __init__(
        self,
        num_mode,
        decoder_depth,
        dim,
        num_heads,
        mlp_ratio,
        dropout,
        future_steps,
        cat_x=False,
    ):
        super().__init__()
        self.num_mode = num_mode
        self.future_steps = future_steps
        self.cat_x = cat_x
        self.decoder_blocks = nn.ModuleList([
            DecoderLayer(dim, num_heads, mlp_ratio, dropout)
            for _ in range(decoder_depth)
        ])
        self.r_pos_emb = FourierEmbedding(3, dim, 64)
        self.r_encoder = PointsEncoder(8, dim)
        self.curv_proc = CurvatureProcessor(kernel_size=5)
        self.q_proj = nn.Linear(2 * dim, dim)
        self.m_emb = nn.Parameter(torch.Tensor(1, 1, num_mode, dim))
        self.m_pos = nn.Parameter(torch.Tensor(1, num_mode, dim))
        if self.cat_x:
            self.cat_x_proj = nn.Linear(2 * dim, dim)
        self.loc_head = MLPLayer(dim, 2 * dim, future_steps * 2)
        self.yaw_head = MLPLayer(dim, 2 * dim, future_steps * 2)
        self.vel_head = MLPLayer(dim, 2 * dim, future_steps * 2)
        self.pi_head = MLPLayer(dim + 1 + 2 + dim, dim, 1)  # 128 + 1 + 2 + 128 = 259
        self.prior_to_q = nn.Linear(2, dim)
        # === 新增：conflict 映射 ===
        self.conflict_to_q = nn.Linear(1, dim)
        self.conflict_to_pi = nn.Linear(1, dim)
        nn.init.normal_(self.m_emb, mean=0.0, std=0.01)
        nn.init.normal_(self.m_pos, mean=0.0, std=0.01)
        self.scene_prior = None

    def forward(self, data, enc_data):
        enc_emb = enc_data["enc_emb"]
        enc_key_padding_mask = enc_data["enc_key_padding_mask"]
        r_pos = data["reference_line"]["position"]
        r_vec = data["reference_line"]["vector"]
        r_ori = data["reference_line"]["orientation"]
        r_valid = data["reference_line"]["valid_mask"]
        r_key_mask = ~r_valid.any(-1)
        bs, R, P = r_ori.shape

        # ===== 接收 SACR 信号 =====
        self.scene_prior = enc_data.get("sacr_prior", None)  # (bs, 2)
        if self.scene_prior is not None:
            self.scene_prior = self.scene_prior.unsqueeze(1).unsqueeze(2)  # (bs,1,1,2)

        # 曲率处理
        kappa_smooth, kappa2_smooth, kappa_gate, kappa_mean, kappa_std = self.curv_proc(r_pos, r_ori, r_valid)

        # 参考线特征
        r_feat = torch.cat([
            r_pos - r_pos[..., 0:1, :2],
            r_vec,
            torch.stack([r_ori.cos(), r_ori.sin()], dim=-1),
            kappa_smooth.unsqueeze(-1),
            kappa2_smooth.unsqueeze(-1)
        ], dim=-1)
        r_valid_flat = r_valid.view(bs * R, P)
        r_feat = r_feat.reshape(bs * R, P, -1)
        r_emb = self.r_encoder(r_feat, r_valid_flat).view(bs, R, -1)
        r_pos_emb = torch.cat([r_pos[:, :, 0], r_ori[:, :, 0, None]], dim=-1)
        r_emb = r_emb + self.r_pos_emb(r_pos_emb)

        # 查询构造
        r_emb = r_emb.unsqueeze(2).repeat(1, 1, self.num_mode, 1)
        m_emb = self.m_emb.repeat(bs, R, 1, 1)
        q = self.q_proj(torch.cat([r_emb, m_emb], dim=-1))

        # ===== SACR 注入 q =====
        if self.scene_prior is not None:
            prior_q = self.prior_to_q(self.scene_prior)  # (bs,1,1,dim)
            q = q + prior_q.repeat(1, R, self.num_mode, 1)

        # === 修复：conflict 注入 q ===
        # 修复 1：不要 mean(1)，而是广播到 R 维度
        if "sacr_conflict" in enc_data:
            conflict = enc_data["sacr_conflict"]  # (bs, A, 1)
            conflict_q = self.conflict_to_q(conflict)  # (bs, A, dim)
            conflict_q = conflict_q.mean(1).unsqueeze(1).unsqueeze(1)  # (bs,1,1,dim)
            q = q + conflict_q.repeat(1, R, self.num_mode, 1)

        # 解码器堆叠
        for blk in self.decoder_blocks:
            q = blk(
                q,
                enc_emb,
                tgt_key_padding_mask=r_key_mask,
                memory_key_padding_mask=enc_key_padding_mask,
                m_pos=self.m_pos,
                kappa_gate=kappa_gate,
            )
            assert torch.isfinite(q).all(), "Decoder produced NaN/Inf"

        if self.cat_x:
            x = enc_emb[:, 0].unsqueeze(1).unsqueeze(2).repeat(1, R, self.num_mode, 1)
            q = self.cat_x_proj(torch.cat([q, x], dim=-1))

        # 轨迹预测
        loc = self.loc_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        yaw = self.yaw_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        vel = self.vel_head(q).view(bs, R, self.num_mode, self.future_steps, 2)

        # ===== pi_input 拼接 =====
        pi_input = torch.cat([
            q,
            kappa_gate.unsqueeze(2).repeat(1, 1, self.num_mode, 1)
        ], dim=-1)

        if self.scene_prior is not None:
            prior_exp = self.scene_prior.expand(-1, R, self.num_mode, -1)
            pi_input = torch.cat([pi_input, prior_exp], dim=-1)

        # === 修复：conflict 注入 pi ===
        if "sacr_conflict" in enc_data:
            conflict = enc_data["sacr_conflict"]
            conflict_pi = self.conflict_to_pi(conflict).mean(1)  # (bs,1,dim)
            conflict_pi = conflict_pi.unsqueeze(1).unsqueeze(2).repeat(1, R, self.num_mode, 1)
            pi_input = torch.cat([pi_input, conflict_pi], dim=-1)

        pi = self.pi_head(pi_input).squeeze(-1)
        traj = torch.cat([loc, yaw, vel], dim=-1)
        return traj, pi
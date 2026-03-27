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
    # x, mask 形状一致（除了被约简维）
    w = mask.float()
    num = (x * w).sum(dim=dim, keepdim=keepdim)
    den = w.sum(dim=dim, keepdim=keepdim).clamp_min(1.0)
    return num / den

def masked_std(x: Tensor, mask: Tensor, dim: int, keepdim: bool = False, eps: float = 1e-6) -> Tensor:
    mu = masked_mean(x, mask, dim=dim, keepdim=True)
    var = masked_mean((x - mu) ** 2, mask, dim=dim, keepdim=True)
    std = torch.sqrt(var + eps)
    return std if keepdim else std.squeeze(dim)


# === 曲率处理模块：有量纲 κ=Δθ/Δs + 掩码平滑 + 可学习温度 ===
class CurvatureProcessor(nn.Module):
    def __init__(self, kernel_size=5):
        super().__init__()
        self.smooth = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.smooth.weight.data.fill_(1.0 / kernel_size)
        # 可学习温度，控制门控强度
        self.beta = nn.Parameter(torch.tensor(1.0))

    def forward(self, r_pos: Tensor, r_ori: Tensor, r_valid: Tensor):
        """
        r_pos:   (bs, R, P, 2)
        r_ori:   (bs, R, P)
        r_valid: (bs, R, P)  bool
        return:
          kappa:         (bs, R, P)        # 有量纲签名曲率
          kappa_smooth:  (bs, R, P)        # 平滑后的 κ
          kappa_gate:    (bs, R, 1)        # 标准化 + 温度后的路线级门
        """
        bs, R, P = r_ori.shape

        # Δθ 使用角度差的连续化
        dtheta = torch.atan2(
            torch.sin(r_ori[..., 1:] - r_ori[..., :-1]),
            torch.cos(r_ori[..., 1:] - r_ori[..., :-1]),
        )  # (bs,R,P-1)

        # Δs 物理弧长
        dp = r_pos[..., 1:, :] - r_pos[..., :-1, :]              # (bs,R,P-1,2)
        ds = dp.norm(dim=-1).clamp_min(1e-3)                     # (bs,R,P-1)

        # 有量纲曲率 κ
        kappa = dtheta / ds                                      # (bs,R,P-1)
        kappa = F.pad(kappa, (1, 0))                             # 首点补 0 → (bs,R,P)

        # 掩码平滑：将无效点用最近有效值前向填充
        # 构造一个前向填充的临时 κ
        kappa_ff = kappa.clone()
        valid_f = r_valid.clone()
        # 把无效点替换为上一个有效点的值（简单前向填充）
        kappa_ff[..., 1:] = torch.where(
            valid_f[..., 1:], kappa_ff[..., 1:], kappa_ff[..., :-1]
        )

        # 1D 平滑（Conv1d）
        curv = kappa_ff.reshape(bs * R, 1, P)
        curv = self.smooth(curv).reshape(bs, R, P)

        # 仍然使用签名（不取绝对值），范围压缩但不过度饱和：tanh(·/c)
        # c 取一个经验尺度，防止大曲率饱和（也可做成参数）
        c = 1.0
        kappa_smooth = torch.tanh(curv / c)

        # 掩码统计的 mean/std（路线级）
        kappa_mean = masked_mean(kappa_smooth, r_valid, dim=-1, keepdim=True)  # (bs,R,1)
        kappa_std  = masked_std(kappa_smooth, r_valid, dim=-1, keepdim=True)   # (bs,R,1)

        # 标准化 + 可学习温度（零均值，跨 R 可比较）
        kappa_gate = (kappa_mean - kappa_mean.detach().mean()) / kappa_std.detach().clamp_min(1e-3)
        kappa_gate = self.beta * kappa_gate  # (bs,R,1)

        return kappa, kappa_smooth, kappa_gate


# === DecoderLayer：零均值 Query 偏置（等价于相对 logits 偏置）+ 模式门控 ===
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

        # 将路线级曲率门映射到 Query 偏置（R<->R）
        self.curv_to_q = nn.Linear(1, dim)     # (bs,R,1) -> (bs,R,D)
        # 模式门控：曲率 × 模式位置  → (bs*R, M) 的门（零均值）
        self.mode_gate = nn.Sequential(
            nn.Linear(dim + 1, dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 2, 1),           # 每个模式一个标量偏置
        )
        # cross-attn 前的曲率条件化
        self.curv_to_crossq = nn.Linear(1, dim)

    def forward(
        self,
        tgt,                               # (bs, R, M, D)
        memory,                            # (bs, N_mem, D)
        tgt_key_padding_mask: Optional[Tensor] = None,      # (bs, R)
        memory_key_padding_mask: Optional[Tensor] = None,   # (bs, N_mem)
        m_pos: Optional[Tensor] = None,    # (1, M, D)
        kappa_gate: Optional[Tensor] = None,                 # (bs, R, 1)
    ):
        bs, R, M, D = tgt.shape

        # -------- R<->R 自注意力：零均值 Query 偏置（等价于相对 logits 偏置）--------
        x = tgt.transpose(1, 2).reshape(bs * M, R, D)   # (bs*M, R, D)
        x_ln = self.norm1(x)

        if (kappa_gate is not None):
            # 将 (bs,R,1) 投到 (bs,R,D)，并做零均值（沿 R）
            q_bias = self.curv_to_q(kappa_gate).squeeze(-1)      # (bs,R,D)
            q_bias = q_bias - q_bias.mean(dim=1, keepdim=True)   # 零均值，避免整体漂移
            q_bias = q_bias.unsqueeze(1).repeat(1, M, 1, 1).reshape(bs * M, R, D)
            q_mod = x_ln + q_bias
        else:
            q_mod = x_ln

        attn_out = self.r2r_attn(
            q_mod, x_ln, x_ln,
            key_padding_mask=tgt_key_padding_mask.repeat_interleave(M, dim=0) if tgt_key_padding_mask is not None else None
        )[0]
        x = x + self.dropout(attn_out)  # 残差

        # -------- M<->M 自注意力：曲率 × 模式 的可分化门控（零均值）--------
        x_rm = x.reshape(bs, M, R, D).transpose(1, 2).reshape(bs * R, M, D)  # (bs*R,M,D)
        x_rm_ln = self.norm2(x_rm)

        if (m_pos is not None) and (kappa_gate is not None):
            # 为每个 (bs*R, m) 生成门值
            kappa_r = kappa_gate.reshape(bs * R, 1).expand(bs * R, M).unsqueeze(-1)  # (bs*R,M,1)
            mpos = m_pos.expand(bs * R, -1, -1)                                      # (bs*R,M,D)
            mg = self.mode_gate(torch.cat([mpos, kappa_r], dim=-1)).squeeze(-1)      # (bs*R,M)
            # 零均值（沿 M），转为对 Q 的偏置
            mg = mg - mg.mean(dim=1, keepdim=True)                                   # (bs*R,M)
            q_bias_m = mg.unsqueeze(-1).expand_as(x_rm_ln)                            # (bs*R,M,D)
            q_rm = x_rm_ln + q_bias_m
        else:
            q_rm = x_rm_ln

        attn_out_m, _ = self.m2m_attn(q_rm + m_pos, x_rm_ln + m_pos, x_rm_ln)
        x_rm = x_rm + self.dropout(attn_out_m)
        x = x_rm.reshape(bs, R, M, D)

        # -------- Cross-attn：查询曲率条件化 --------
        x_flat = x.view(bs, R * M, D)
        x_flat_ln = self.norm3(x_flat)
        if kappa_gate is not None:
            # (bs,R,1) → (bs,R*M,D)
            q_bias_cross = self.curv_to_crossq(kappa_gate).repeat_interleave(M, dim=1)  # (bs,R* M,D)
            q_bias_cross = q_bias_cross - q_bias_cross.mean(dim=1, keepdim=True)
            q_cross = x_flat_ln + q_bias_cross
        else:
            q_cross = x_flat_ln

        attn_out_c = self.cross_attn(q_cross, memory, memory, key_padding_mask=memory_key_padding_mask)[0]
        x_flat = x_flat + self.dropout(attn_out_c)

        # -------- FFN --------
        y = self.ffn(self.norm4(x_flat))
        x_flat = x_flat + self.dropout(y)

        return x_flat.reshape(bs, R, M, D)


# === PlanningDecoder：引入 κ=Δθ/Δs，掩码统计；pi/head 曲率敏感 ===
class PlanningDecoder(nn.Module):
    def __init__(self, num_mode, decoder_depth, dim, num_heads, mlp_ratio, dropout, future_steps, cat_x=False):
        super().__init__()
        self.num_mode = num_mode
        self.future_steps = future_steps
        self.cat_x = cat_x

        self.decoder_blocks = nn.ModuleList([
            DecoderLayer(dim, num_heads, mlp_ratio, dropout)
            for _ in range(decoder_depth)
        ])

        self.r_pos_emb = FourierEmbedding(3, dim, 64)
        self.r_encoder = PointsEncoder(7, dim)  # + 曲率通道
        self.curv_proc = CurvatureProcessor(kernel_size=5)

        self.q_proj = nn.Linear(2 * dim, dim)
        self.m_emb = nn.Parameter(torch.Tensor(1, 1, num_mode, dim))
        self.m_pos = nn.Parameter(torch.Tensor(1, num_mode, dim))

        # 轨迹头：拼接 (路线级 kappa_mean, kappa_std) 作为条件
        self.loc_head = MLPLayer(dim + 2, 2 * dim, future_steps * 2)
        self.yaw_head = MLPLayer(dim + 2, 2 * dim, future_steps * 2)
        self.vel_head = MLPLayer(dim + 2, 2 * dim, future_steps * 2)
        # pi 也对曲率敏感（更利于在弯道分配不同模式）
        self.pi_head = MLPLayer(dim + 1, dim, 1)

        nn.init.normal_(self.m_emb, 0, 0.01)
        nn.init.normal_(self.m_pos, 0, 0.01)

    def forward(self, data, enc_data):
        enc_emb = enc_data["enc_emb"]
        enc_key_padding_mask = enc_data["enc_key_padding_mask"]  # (bs, N_mem)

        r_pos = data["reference_line"]["position"]       # (bs,R,P,2)
        r_vec = data["reference_line"]["vector"]         # (bs,R,P,2)
        r_ori = data["reference_line"]["orientation"]    # (bs,R,P)
        r_valid = data["reference_line"]["valid_mask"]   # (bs,R,P) bool
        r_key_mask = ~r_valid.any(-1)                    # (bs,R)
        bs, R, P = r_ori.shape

        # === (1) κ=Δθ/Δs + 掩码平滑 + 门控 ===
        kappa, kappa_smooth, kappa_gate = self.curv_proc(r_pos, r_ori, r_valid)  # (bs,R,P), (bs,R,P), (bs,R,1)

        # === 参考线 per-point 特征（含平滑 κ） ===
        r_feat = torch.cat([
            r_pos - r_pos[..., 0:1, :2],                 # 相对起点坐标
            r_vec,
            torch.stack([r_ori.cos(), r_ori.sin()], dim=-1),
            kappa_smooth.unsqueeze(-1)                   # 第7维：平滑曲率
        ], dim=-1)                                       # (bs,R,P,7)

        # PointsEncoder
        r_feat = r_feat.reshape(bs * R, P, -1)
        r_valid_flat = r_valid.view(bs * R, P)
        r_emb = self.r_encoder(r_feat, r_valid_flat).view(bs, R, -1)   # (bs,R,D)

        # 起点 (x,y,θ) 的 Fourier 位置编码
        r_pos_emb = torch.cat([r_pos[:, :, 0], r_ori[:, :, 0, None]], dim=-1)  # (bs,R,3)
        r_emb = r_emb + self.r_pos_emb(r_pos_emb)                               # (bs,R,D)

        # (R,M) 查询构造
        r_emb = r_emb.unsqueeze(2).repeat(1, 1, self.num_mode, 1)               # (bs,R,M,D)
        m_emb = self.m_emb.repeat(bs, R, 1, 1)                                  # (bs,R,M,D)
        q = self.q_proj(torch.cat([r_emb, m_emb], dim=-1))                      # (bs,R,M,D)

        # 解码器堆叠
        for blk in self.decoder_blocks:
            q = blk(
                q, enc_emb,
                tgt_key_padding_mask=r_key_mask,
                memory_key_padding_mask=enc_key_padding_mask,
                m_pos=self.m_pos,
                kappa_gate=kappa_gate,  # (bs,R,1)
            )
            assert torch.isfinite(q).all()

        # === (4) 曲率条件化的轨迹头 & 曲率敏感 pi ===
        # 掩码统计的 mean/std
        kappa_mean = masked_mean(kappa_smooth, r_valid, dim=-1, keepdim=True)   # (bs,R,1)
        kappa_std  = masked_std(kappa_smooth,  r_valid, dim=-1, keepdim=True)   # (bs,R,1)
        curv_stats = torch.cat([kappa_mean, kappa_std], dim=-1)                 # (bs,R,2)
        curv_stats = curv_stats.unsqueeze(2).repeat(1, 1, self.num_mode, 1)     # (bs,R,M,2)

        q_cond = torch.cat([q, curv_stats], dim=-1)                              # (bs,R,M,D+2)

        loc = self.loc_head(q_cond).view(bs, R, self.num_mode, self.future_steps, 2)
        yaw = self.yaw_head(q_cond).view(bs, R, self.num_mode, self.future_steps, 2)
        vel = self.vel_head(q_cond).view(bs, R, self.num_mode, self.future_steps, 2)

        # pi：拼接路线级门（kappa_gate）让模式选择对弯道敏感
        pi = self.pi_head(torch.cat([q, kappa_gate.unsqueeze(2).repeat(1, 1, self.num_mode, 1)], dim=-1)).squeeze(-1)

        traj = torch.cat([loc, yaw, vel], dim=-1)  # (bs,R,M,T,6)
        return traj, pi

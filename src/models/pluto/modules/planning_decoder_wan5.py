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


# ===== 曲率处理模块：添加二阶曲率计算 + 平滑（更新1：引入高阶曲率） =====
class CurvatureProcessor(nn.Module):
    def __init__(self, kernel_size=5):
        super().__init__()
        self.smooth = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)
        nn.init.constant_(self.smooth.weight, 1.0 / kernel_size)  # 固定均匀平滑，非可学习
        self.beta = nn.Parameter(torch.tensor(1.0))  # 可学习门控温度

    def forward(self, r_pos: Tensor, r_ori: Tensor, r_valid: Tensor):
        """
        r_pos:   (bs, R, P, 2) - 参考线位置
        r_ori:   (bs, R, P) - 参考线朝向（弧度）
        r_valid: (bs, R, P) - 有效性掩码（bool）
        return:
          kappa_smooth:  (bs, R, P) - 平滑一阶曲率
          kappa2_smooth: (bs, R, P) - 平滑二阶曲率 (dκ/ds)
          kappa_gate:    (bs, R, 1) - 路线级门控信号（基于一阶均值）
          kappa_mean:    (bs, R, 1) - 一阶平滑曲率的均值
          kappa_std:     (bs, R, 1) - 一阶平滑曲率的标准差
        """
        bs, R, P = r_ori.shape

        # 计算一阶曲率 κ = Δθ/Δs
        dtheta = torch.atan2(
            torch.sin(r_ori[..., 1:] - r_ori[..., :-1]),
            torch.cos(r_ori[..., 1:] - r_ori[..., :-1]),
        )  # (bs, R, P-1)
        dp = r_pos[..., 1:, :] - r_pos[..., :-1, :]  # (bs, R, P-1, 2)
        ds = dp.norm(dim=-1).clamp_min(1e-2)  # 增大clamp_min以防噪声 (bs, R, P-1)
        kappa = dtheta / ds  # (bs, R, P-1)
        kappa = F.pad(kappa, (1, 0))  # (bs, R, P)

        # 掩码前向填充无效点
        kappa_ff = kappa.clone()
        kappa_ff[..., 1:] = torch.where(r_valid[..., 1:], kappa_ff[..., 1:], kappa_ff[..., :-1])

        # 平滑一阶曲率
        curv = self.smooth(kappa_ff.reshape(bs * R, 1, P)).reshape(bs, R, P)
        kappa_smooth = torch.tanh(curv / 1.0)  # 固定缩放，移除可学习c

        # 计算二阶曲率 κ2 = Δκ / Δs（使用平滑后的kappa_smooth以减少噪声）
        dkappa = kappa_smooth[..., 1:] - kappa_smooth[..., :-1]  # (bs, R, P-1)
        kappa2 = dkappa / ds  # (bs, R, P-1)，复用ds
        kappa2 = F.pad(kappa2, (1, 0))  # (bs, R, P)

        # 平滑二阶曲率（类似处理）
        kappa2_ff = kappa2.clone()
        kappa2_ff[..., 1:] = torch.where(r_valid[..., 1:], kappa2_ff[..., 1:], kappa2_ff[..., :-1])
        curv2 = self.smooth(kappa2_ff.reshape(bs * R, 1, P)).reshape(bs, R, P)
        kappa2_smooth = torch.tanh(curv2 / 1.0)  # 同上

        # 路线级统计（基于一阶曲率，避免二阶引入过多噪声）
        kappa_mean = masked_mean(kappa_smooth, r_valid, dim=-1, keepdim=True)  # (bs, R, 1)
        kappa_std = masked_std(kappa_smooth, r_valid, dim=-1, keepdim=True)  # (bs, R, 1)

        # 门控信号（简化，只用mean）
        kappa_gate = self.beta * kappa_mean  # (bs, R, 1)

        return kappa_smooth, kappa2_smooth, kappa_gate, kappa_mean, kappa_std


# ===== 解码器层：扩展曲率偏置到cross_attn（更新2：轻度扩展到交叉注意力） =====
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
        self.curv_to_q = nn.Linear(1, dim)  # 曲率到r2r查询偏置的映射
        self.curv_to_crossq = nn.Linear(1, dim)  # 新增：曲率到cross_attn查询偏置的映射

    def forward(
        self,
        tgt: Tensor,  # (bs, R, M, dim)
        memory: Tensor,  # (bs, N_mem, dim)
        tgt_key_padding_mask: Optional[Tensor] = None,  # (bs, R)
        memory_key_padding_mask: Optional[Tensor] = None,  # (bs, N_mem)
        m_pos: Optional[Tensor] = None,  # (1, M, dim)
        kappa_gate: Optional[Tensor] = None,  # (bs, R, 1)
    ):
        bs, R, M, D = tgt.shape

        # r2r 自注意力：添加曲率查询偏置
        x = tgt.transpose(1, 2).reshape(bs * M, R, D)  # (bs*M, R, D)
        x_ln = self.norm1(x)
        if kappa_gate is not None:
            q_bias = self.curv_to_q(kappa_gate).squeeze(-1)  # (bs, R, D)
            q_mod = x_ln + q_bias.unsqueeze(1).repeat(1, M, 1, 1).reshape(bs * M, R, D)
        else:
            q_mod = x_ln
        attn_out = self.r2r_attn(
            q_mod, x_ln, x_ln,
            key_padding_mask=tgt_key_padding_mask.repeat_interleave(M, dim=0) if tgt_key_padding_mask is not None else None
        )[0]
        x = x + self.dropout(attn_out)

        # m2m 自注意力：恢复基线设计
        x_rm = x.reshape(bs, M, R, D).transpose(1, 2).reshape(bs * R, M, D)  # (bs*R, M, D)
        x_rm_ln = self.norm2(x_rm)
        attn_out_m, _ = self.m2m_attn(
            x_rm_ln + m_pos,
            x_rm_ln + m_pos,
            x_rm_ln
        )
        x_rm = x_rm + self.dropout(attn_out_m)
        x = x_rm.reshape(bs, R, M, D)

        # 交叉注意力：新增曲率查询偏置（轻度扩展，避免复杂）
        x_flat = x.view(bs, R * M, D)
        x_flat_ln = self.norm3(x_flat)
        if kappa_gate is not None:
            q_bias_cross = self.curv_to_crossq(kappa_gate).squeeze(-1).repeat_interleave(M, dim=1)  # (bs, R*M, D)
            q_cross = x_flat_ln + q_bias_cross
        else:
            q_cross = x_flat_ln
        attn_out_c = self.cross_attn(
            q_cross, memory, memory,
            key_padding_mask=memory_key_padding_mask
        )[0]
        x_flat = x_flat + self.dropout(attn_out_c)

        # 前馈网络
        y = self.ffn(self.norm4(x_flat))
        x_flat = x_flat + self.dropout(y)
        return x_flat.reshape(bs, R, M, D)


# ===== 规划解码器：整合高阶曲率到特征中 =====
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

        self.r_pos_emb = FourierEmbedding(3, dim, 64)  # (x0, y0, θ0)
        self.r_encoder = PointsEncoder(8, dim)  # 输入维度：Δx,Δy,vx,vy,cosθ,sinθ,κ_smooth,κ2_smooth（更新为8）
        self.curv_proc = CurvatureProcessor(kernel_size=5)
        self.q_proj = nn.Linear(2 * dim, dim)
        self.m_emb = nn.Parameter(torch.Tensor(1, 1, num_mode, dim))
        self.m_pos = nn.Parameter(torch.Tensor(1, num_mode, dim))

        if self.cat_x:
            self.cat_x_proj = nn.Linear(2 * dim, dim)

        self.loc_head = MLPLayer(dim, 2 * dim, future_steps * 2)  # 恢复基线设计
        self.yaw_head = MLPLayer(dim, 2 * dim, future_steps * 2)
        self.vel_head = MLPLayer(dim, 2 * dim, future_steps * 2)
        self.pi_head = MLPLayer(dim + 1, dim, 1)  # 简化：只拼接kappa_gate（单一信号，避免std噪声）

        nn.init.normal_(self.m_emb, mean=0.0, std=0.01)
        nn.init.normal_(self.m_pos, mean=0.0, std=0.01)

    def forward(self, data, enc_data):
        """
        data['reference_line'] 包含：
            position:   (bs, R, P, 2)
            vector:     (bs, R, P, 2)
            orientation:(bs, R, P)
            valid_mask: (bs, R, P) bool
        enc_data:
            enc_emb:               (bs, N_mem, dim)
            enc_key_padding_mask:  (bs, N_mem) bool
        return:
            traj: (bs, R, M, T, 6) - 轨迹 (x, y, cosθ, sinθ, vx, vy)
            pi:   (bs, R, M) - 模式概率 logits
        """
        enc_emb = enc_data["enc_emb"]
        enc_key_padding_mask = enc_data["enc_key_padding_mask"]
        r_pos = data["reference_line"]["position"]
        r_vec = data["reference_line"]["vector"]
        r_ori = data["reference_line"]["orientation"]
        r_valid = data["reference_line"]["valid_mask"]
        r_key_mask = ~r_valid.any(-1)
        bs, R, P = r_ori.shape

        # 曲率处理（更新：输出kappa2_smooth）
        kappa_smooth, kappa2_smooth, kappa_gate, kappa_mean, kappa_std = self.curv_proc(r_pos, r_ori, r_valid)

        # 参考线特征：添加平滑一阶 + 二阶曲率（更新为8维，移除原始kappa）
        r_feat = torch.cat([
            r_pos - r_pos[..., 0:1, :2],  # 相对起点坐标
            r_vec,
            torch.stack([r_ori.cos(), r_ori.sin()], dim=-1),
            kappa_smooth.unsqueeze(-1),  # 平滑一阶曲率
            kappa2_smooth.unsqueeze(-1)  # 平滑二阶曲率
        ], dim=-1)  # (bs, R, P, 8)

        r_valid_flat = r_valid.view(bs * R, P)
        r_feat = r_feat.reshape(bs * R, P, -1)
        r_emb = self.r_encoder(r_feat, r_valid_flat).view(bs, R, -1)  # (bs, R, dim)

        r_pos_emb = torch.cat([r_pos[:, :, 0], r_ori[:, :, 0, None]], dim=-1)  # (bs, R, 3)
        r_emb = r_emb + self.r_pos_emb(r_pos_emb)

        # 查询构造
        r_emb = r_emb.unsqueeze(2).repeat(1, 1, self.num_mode, 1)  # (bs, R, M, dim)
        m_emb = self.m_emb.repeat(bs, R, 1, 1)  # (bs, R, M, dim)
        q = self.q_proj(torch.cat([r_emb, m_emb], dim=-1))  # (bs, R, M, dim)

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

        # 可选的上下文拼接
        if self.cat_x:
            x = enc_emb[:, 0].unsqueeze(1).unsqueeze(2).repeat(1, R, self.num_mode, 1)
            q = self.cat_x_proj(torch.cat([q, x], dim=-1))

        # 轨迹预测：恢复基线设计
        loc = self.loc_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        yaw = self.yaw_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        vel = self.vel_head(q).view(bs, R, self.num_mode, self.future_steps, 2)

        # 概率预测：简化拼接kappa_gate，返回logits（移除softmax，避免梯度问题）
        pi_input = torch.cat([
            q,
            kappa_gate.unsqueeze(2).repeat(1, 1, self.num_mode, 1)
        ], dim=-1)  # (bs, R, M, dim+1)

        pi = self.pi_head(pi_input).squeeze(-1)  # (bs, R, M) logits

        traj = torch.cat([loc, yaw, vel], dim=-1)  # (bs, R, M, T, 6)
        return traj, pi
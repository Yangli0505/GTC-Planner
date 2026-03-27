from typing import Optional, Tuple
import math
import torch
import torch.nn as nn
from torch import Tensor

from ..layers.embedding import PointsEncoder
from ..layers.fourier_embedding import FourierEmbedding
from ..layers.mlp_layer import MLPLayer


# ========== 基础时间嵌入 ==========
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: Tensor):  # t: (B,) 或 (B,1)
        # 标准正余弦时间嵌入
        half = self.dim // 2
        freqs = torch.exp(torch.arange(half, device=t.device) * (-math.log(10000.0) / (half - 1)))
        args = t.float().unsqueeze(-1) * freqs  # (B, half)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (B, dim)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb


# ========== 条件化去噪器（共享权重 UNet/Transformer 的轻量版本） ==========
class DenoiseBlock(nn.Module):
    """
    对 (traj, cond) 做一次条件化变换:
      - traj: (bs, R, M, T, C)  这里 C=6: (loc2 + yaw2 + vel2)
      - cond: 字典，包含 q (bs,R,M,D)、enc_emb (bs,N,D)、可选掩码
    """
    def __init__(self, traj_c: int, hidden: int, cond_dim: int, use_cross_attn: bool = True,  mem_in_dim: int = 256):
        super().__init__()
        self.in_proj = nn.Linear(traj_c, hidden)
        self.norm_in = nn.LayerNorm(hidden)
        self.time_film = nn.Sequential(
            nn.Linear(cond_dim, hidden*2), nn.SiLU(),
            nn.Linear(hidden*2, hidden*2)
        )
        self.self_attn = nn.MultiheadAttention(hidden, num_heads=4, batch_first=True, dropout=0.1)

        self.use_cross = use_cross_attn
        if self.use_cross:
            self.mem_in = nn.Linear(mem_in_dim, hidden)
            self.cross_attn = nn.MultiheadAttention(hidden, num_heads=4, batch_first=True, dropout=0.1)

        self.ff = nn.Sequential(
            nn.Linear(hidden, hidden*4), nn.GELU(),
            nn.Linear(hidden*4, hidden)
        )
        self.out_proj = nn.Linear(hidden, traj_c)

    def forward(self, traj: Tensor, q: Tensor, t_emb: Tensor,
                enc_emb: Optional[Tensor]=None,
                enc_key_padding_mask: Optional[Tensor]=None) -> Tensor:
        """
        traj: (bs,R,M,T,C)
        q:    (bs,R,M,D)
        t_emb:(bs,cond_dim)
        enc_emb: (bs,N,D)
        """
        bs, R, M, T, C = traj.shape
        H = q.shape[-1]
        x = traj.reshape(bs*R*M, T, C)
        x = self.in_proj(x)                     # (B',T,Hid)
        x = self.norm_in(x)

        # 组装 FiLM 条件：把 q 与 t_emb 拼起来得到 cond
        # 将 q 聚到每个步长上（简单重复或 Tile）
        q_flat = q.reshape(bs*R*M, 1, H).repeat(1, T, 1)   # (B',T,H)
        # q_flat: (B', T, H)，其中 B' = bs * R * M
        Bprime = bs * R * M
        # t_emb: (bs, t_dim)  ->  (B', t_dim)
        t_emb_B = t_emb.repeat_interleave(R * M, dim=0)              # (B', t_dim)
        # 拼条件：把 (B', t_dim) 扩展到时间维 T 后与 q_flat 拼接
        cond = torch.cat(
            [q_flat, t_emb_B.unsqueeze(1).expand(Bprime, T, t_emb_B.size(-1))],
            dim=-1
        )  # (B', T, H + t_dim)

        # 用 time_film 产出 (gamma, beta)
        film = self.time_film(cond)              # (B',T,2*Hid)
        gamma, beta = film.chunk(2, dim=-1)
        x = x * (1 + gamma) + beta              # FiLM

        # 自注意 (对时间轴)
        x2, _ = self.self_attn(x, x, x)         # (B',T,Hid)
        x = x + x2

        # 跨注意 (对 enc_emb)，让去噪尊重场景记忆
        # if self.use_cross and enc_emb is not None:
        #     # 对 enc_emb 做线性映射到隐层维度
        #     mem = self.cross_kv_proj(enc_emb)               # (bs,N,Hid)
        #     mem = mem.unsqueeze(1).repeat(1, R*M, 1, 1)     # (bs,R*M,N,Hid)
        #     mem = mem.reshape(bs*R*M, mem.shape[2], mem.shape[3])  # (B',N,Hid)
        #     x2, _ = self.cross_attn(x, mem, mem, key_padding_mask=enc_key_padding_mask)
        #     x = x + x2

        # 替换 DenoiseBlock.forward 内 cross-attn 部分
        if self.use_cross and enc_emb is not None:
            # enc_key_padding_mask: (bs, N) -> (bs*R*M, N)
            if enc_key_padding_mask is not None:
                enc_mask = enc_key_padding_mask.to(torch.bool).unsqueeze(1).repeat(1, R*M, 1)\
                                                .reshape(bs*R*M, -1)
            else:
                enc_mask = None

            mem = self.mem_in(enc_emb)                    # (bs,N,Hid) 见②
            mem = mem.unsqueeze(1).repeat(1, R*M, 1, 1)   # (bs,R*M,N,Hid)
            mem = mem.reshape(bs*R*M, mem.shape[2], mem.shape[3])
            x2, _ = self.cross_attn(x, mem, mem, key_padding_mask=enc_mask)
            x = x + x2
        # 前馈
        x = x + self.ff(x)
        out = self.out_proj(x)                  # (B',T,C)
        out = out.reshape(bs, R, M, T, C)
        return out


class ConditionalDiffusionRefiner(nn.Module):
    """
    扩散式迭代细化（K步，权重共享），不改外部 loss：
    - 输入 traj0（来自原本 MLP heads）
    - 多步去噪得到 trajK
    - 训练时直接对 trajK 用你原有的损失
    """
    def __init__(self, traj_channels=6, hidden=256, q_dim=256, t_dim=128,
                 num_steps=8, use_cross_attn=True, noise_schedule: str = "cosine"):
        super().__init__()
        self.num_steps = num_steps
        self.noise_emb = SinusoidalTimeEmbedding(t_dim)
        self.block = DenoiseBlock(traj_channels, hidden,
                          cond_dim=q_dim + t_dim,
                          use_cross_attn=use_cross_attn,
                          mem_in_dim=q_dim)  # 关键

        # 预定义一个单调递减的“噪声强度”表（伪扩散/DDIM风格）
        self.register_buffer("sigma_table", self._make_sigma_table(num_steps, schedule=noise_schedule))

        # 学习一个全局步长缩放，便于收敛（可选）
        self.step_scale = nn.Parameter(torch.tensor(1.0))

    def _make_sigma_table(self, K: int, schedule="cosine"):
        # K 个噪声强度（大->小），数值不需要和真实扩散完全一致
        if schedule == "cosine":
            # 简单余弦表：从 0.8 降到 0.0
            t = torch.linspace(0, 1, K+1)[:-1]
            sigma = 0.5 * (1 + torch.cos(math.pi * t)) * 0.8
        else:
            sigma = torch.linspace(0.7, 0.0, K)
        return sigma.float()

    def forward(self, traj_init: Tensor, q: Tensor,
                enc_emb: Optional[Tensor]=None,
                enc_key_padding_mask: Optional[Tensor]=None,
                detach_cond: bool = False) -> Tensor:
        """
        traj_init: (bs,R,M,T,6)
        q:        (bs,R,M,D)
        """
        bs, R, M, T, C = traj_init.shape
        traj = traj_init

        # 可选：防止梯度回流到 encoder（更稳定）
        if detach_cond:
            q = q.detach()
            enc_emb = enc_emb.detach() if enc_emb is not None else None

        for k in range(self.num_steps):
            # 时间嵌入，归一到[0,1]
            t_scalar = torch.full((bs,), float(k)/max(self.num_steps-1,1), device=traj.device)
            t_emb = self.noise_emb(t_scalar)  # (bs, t_dim)

            # 先加一点噪声（training/推理都加，形成“去噪任务”）
            sigma_k = (self.sigma_table[k] * self.step_scale.clamp_min(0.1)).to(traj.dtype)
            noise   = torch.randn_like(traj) * sigma_k
            traj_noisy = traj + noise


            # 条件去噪一步（共享权重）
            delta = self.block(traj_noisy, q, t_emb, enc_emb, enc_key_padding_mask)
            # 近似 DDIM 的“朝向净化”更新（步长可调）
            traj = traj_noisy - delta
            # --- yaw (cos,sin) 单位化，保持在单位圆上 ---
            yaw = traj[..., 2:4]
            norm = torch.clamp(yaw.norm(dim=-1, keepdim=True), min=1e-6)
            traj = torch.cat([traj[..., :2], yaw / norm, traj[..., 4:]], dim=-1)
            if torch.isnan(traj).any():
                print(f"NaN detected at step {k}")
                print("traj stats:", traj.min().item(), traj.max().item(), traj.mean().item())
        return traj  # traj_K


class DecoderLayer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, dropout) -> None:
        super().__init__()
        self.dim = dim

        self.r2r_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.m2m_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim),
        )

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.norm4 = nn.LayerNorm(dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        tgt,
        memory,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        m_pos: Optional[Tensor] = None,
    ):
        """
        tgt: (bs, R, M, dim)
        tgt_key_padding_mask: (bs, R)
        """
        bs, R, M, D = tgt.shape

        tgt = tgt.transpose(1, 2).reshape(bs * M, R, D)
        tgt2 = self.norm1(tgt)
        tgt2 = self.r2r_attn(
            tgt2, tgt2, tgt2, key_padding_mask=tgt_key_padding_mask.repeat(M, 1)
        )[0]
        tgt = tgt + self.dropout1(tgt2)

        tgt_tmp = tgt.reshape(bs, M, R, D).transpose(1, 2).reshape(bs * R, M, D)
        tgt_valid_mask = ~tgt_key_padding_mask.reshape(-1)
        tgt_valid = tgt_tmp[tgt_valid_mask]
        tgt2_valid = self.norm2(tgt_valid)
        tgt2_valid, _ = self.m2m_attn(
            tgt2_valid + m_pos, tgt2_valid + m_pos, tgt2_valid
        )
        tgt_valid = tgt_valid + self.dropout2(tgt2_valid)
        tgt = torch.zeros_like(tgt_tmp)
        tgt[tgt_valid_mask] = tgt_valid

        tgt = tgt.reshape(bs, R, M, D).reshape(bs, R * M, D)
        tgt2 = self.norm3(tgt)
        tgt2 = self.cross_attn(
            tgt2, memory, memory, key_padding_mask=memory_key_padding_mask
        )[0]

        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm4(tgt)
        tgt2 = self.ffn(tgt2)
        tgt = tgt + self.dropout3(tgt2)
        tgt = tgt.reshape(bs, R, M, D)

        return tgt
    
class PlanningDecoder(nn.Module):
    def __init__(self,
                 num_mode, decoder_depth, dim, num_heads, mlp_ratio, dropout,
                 future_steps, yaw_constraint=False, cat_x=False,
                 use_diffusion: bool = True,
                 diffusion_steps: int = 8,
                 diffusion_hidden: int = 256,
                 diffusion_use_cross_attn: bool = True,
                 epoch_steps: int = 45592):  # 假设总步数为 25 个 epoch，每个 epoch 45592 步
        super().__init__()

        self.num_mode = num_mode
        self.future_steps = future_steps
        self.yaw_constraint = yaw_constraint
        self.cat_x = cat_x
        self.use_diffusion = use_diffusion  # 默认值，稍后根据 step 控制
        self.diffusion_steps = diffusion_steps
        self.epoch_steps = epoch_steps  # 每个 epoch 的步数

        self.decoder_blocks = nn.ModuleList(
            [DecoderLayer(dim, num_heads, mlp_ratio, dropout) for _ in range(decoder_depth)]
        )

        self.r_pos_emb = FourierEmbedding(3, dim, 64)
        self.r_encoder = PointsEncoder(6, dim)
        self.q_proj = nn.Linear(2 * dim, dim)

        self.m_emb = nn.Parameter(torch.Tensor(1, 1, num_mode, dim))
        self.m_pos = nn.Parameter(torch.Tensor(1, num_mode, dim))

        if self.cat_x:
            self.cat_x_proj = nn.Linear(2 * dim, dim)

        # 原有三头 + pi
        self.loc_head = MLPLayer(dim, 2 * dim, self.future_steps * 2)
        self.yaw_head = MLPLayer(dim, 2 * dim, self.future_steps * 2)
        self.vel_head = MLPLayer(dim, 2 * dim, self.future_steps * 2)
        self.pi_head  = MLPLayer(dim, dim, 1)

        # 扩散细化器（不改外部 loss）
        if self.use_diffusion:
            self.diff_refiner = ConditionalDiffusionRefiner(
                traj_channels=6, hidden=diffusion_hidden, q_dim=dim,
                t_dim=128, num_steps=diffusion_steps,
                use_cross_attn=diffusion_use_cross_attn, noise_schedule="cosine"
            )

        nn.init.normal_(self.m_emb, mean=0.0, std=0.01)
        nn.init.normal_(self.m_pos, mean=0.0, std=0.01)

        self.current_step = 0  # 新增的变量，用于动态切换训练策略

    def forward(self, data, enc_data) -> Tuple[Tensor, Tensor]:
        # 每次调用 forward 时递增 step
        if self.training and torch.is_grad_enabled():
            self.current_step += 1

        # 根据 current_step 控制训练阶段
        if self.current_step <= (15 * self.epoch_steps):  # 1-15 epoch 阶段
            self.use_diffusion = False  # 只训练 Decoder
            detach_cond = False         # Decoder 不需要冻结条件
        elif self.current_step <= (20 * self.epoch_steps):  # 16-20 epoch 阶段
            self.use_diffusion = True   # 启用 Diffusion 进行预热
            detach_cond = True          # 只训练细化器，冻结条件（detach）
        else:  # 21-25 epoch 阶段
            self.use_diffusion = True   # 启用 Diffusion 进行联合训练
            detach_cond = False         # 细化器和 Decoder 一起训练

        # 解码部分
        enc_emb = enc_data["enc_emb"]
        enc_key_padding_mask = enc_data["enc_key_padding_mask"]

        r_position = data["reference_line"]["position"]
        r_vector = data["reference_line"]["vector"]
        r_orientation = data["reference_line"]["orientation"]
        r_valid_mask = data["reference_line"]["valid_mask"]
        r_key_padding_mask = ~r_valid_mask.any(-1)

        r_feature = torch.cat(
            [
                r_position - r_position[..., 0:1, :2],
                r_vector,
                torch.stack([r_orientation.cos(), r_orientation.sin()], dim=-1),
            ],
            dim=-1,
        )

        bs, R, P, C = r_feature.shape
        r_valid_mask_flat = r_valid_mask.view(bs * R, P)
        r_feature = r_feature.reshape(bs * R, P, C)
        r_emb = self.r_encoder(r_feature, r_valid_mask_flat).view(bs, R, -1)

        r_pos = torch.cat([r_position[:, :, 0], r_orientation[:, :, 0, None]], dim=-1)
        r_emb = r_emb + self.r_pos_emb(r_pos)

        r_emb = r_emb.unsqueeze(2).repeat(1, 1, self.num_mode, 1)
        m_emb = self.m_emb.repeat(bs, R, 1, 1)
        q = self.q_proj(torch.cat([r_emb, m_emb], dim=-1))

        for blk in self.decoder_blocks:
            q = blk(
                q, enc_emb,
                tgt_key_padding_mask=r_key_padding_mask,
                memory_key_padding_mask=enc_key_padding_mask,
                m_pos=self.m_pos,
            )

        if self.cat_x:
            x = enc_emb[:, 0].unsqueeze(1).unsqueeze(2).repeat(1, R, self.num_mode, 1)
            q = self.cat_x_proj(torch.cat([q, x], dim=-1))

        loc = self.loc_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        yaw = self.yaw_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        vel = self.vel_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        pi  = self.pi_head(q).squeeze(-1)
        traj0 = torch.cat([loc, yaw, vel], dim=-1)
        if torch.isnan(traj0).any():
            print("NaN detected in traj0 (Decoder output)")
            print("traj0 stats:", traj0.min().item(), traj0.max().item(), traj0.mean().item())

        # 扩散式迭代细化
        if self.use_diffusion:
            traj = self.diff_refiner(
                traj_init=traj0, q=q,
                enc_emb=enc_emb,
                enc_key_padding_mask=enc_key_padding_mask,
                detach_cond=detach_cond
            )
        else:
            traj = traj0

        return traj, pi

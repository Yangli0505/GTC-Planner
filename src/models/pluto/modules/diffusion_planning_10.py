from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

# 假设原layers模块可用；否则使用以下简化版
from ..layers.embedding import PointsEncoder
from ..layers.fourier_embedding import FourierEmbedding
from ..layers.mlp_layer import MLPLayer

class DecoderLayer(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: int, dropout: float) -> None:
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
            nn.ReLU(inplace=True),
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
        tgt: Tensor,
        memory: Tensor,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        m_pos: Optional[Tensor] = None,
    ) -> Tensor:
        """
        tgt: (bs, R, M, dim)
        tgt_key_padding_mask: (bs, R)
        """
        bs, R, M, D = tgt.shape

        tgt = tgt.transpose(1, 2).reshape(bs * M, R, D)
        tgt2 = self.norm1(tgt)
        tgt2, _ = self.r2r_attn(
            tgt2, tgt2, tgt2, key_padding_mask=tgt_key_padding_mask.repeat(M, 1).bool() if tgt_key_padding_mask is not None else None
        )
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

        tgt = tgt.reshape(bs, R, M, D).view(bs, R * M, D)
        tgt2 = self.norm3(tgt)
        tgt2, _ = self.cross_attn(
            tgt2, memory, memory, key_padding_mask=memory_key_padding_mask.bool() if memory_key_padding_mask is not None else None
        )

        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm4(tgt)
        tgt2 = self.ffn(tgt2)
        tgt = tgt + self.dropout3(tgt2)
        tgt = tgt.reshape(bs, R, M, D)

        return tgt


# 轻量化DiffusionRefiner：MLP-based denoiser（替换Transformer）
class DiffusionRefiner(nn.Module):
    def __init__(
        self,
        traj_dim: int = 6,
        future_steps: int = 50,
        dim: int = 256,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
        num_timesteps: int = 1000,
        refine_steps: int = 4,
        reduced_dim: int = 128,  # 新增：MLP dim减半
    ):
        super().__init__()
        self.traj_dim = traj_dim
        self.future_steps = future_steps
        self.num_timesteps = num_timesteps
        self.refine_steps = refine_steps
        self.reduced_dim = reduced_dim

        # 噪声调度（不变）
        betas = torch.linspace(1e-4, 0.02, num_timesteps)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", 1. - betas)
        self.register_buffer("alphas_cumprod", torch.cumprod(self.alphas, dim=0))
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(self.alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1. - self.alphas_cumprod))

        # 时间嵌入（减dim）
        self.time_emb = nn.Sequential(
            nn.Linear(1, reduced_dim // 4),
            nn.SiLU(),
            nn.Linear(reduced_dim // 4, reduced_dim),
        )
        # 条件投影 (q_emb + r_emb → reduced_dim)
        cond_dim = dim * 2
        self.cond_proj = nn.Linear(cond_dim, reduced_dim)
        # 输入投影（noisy_traj + cond + t → reduced_dim）
        self.input_proj = nn.Linear(traj_dim + 2 * reduced_dim, reduced_dim)

        # 轻量denoise_net：ResMLP (4层残差MLP，无注意力)
        def res_block(in_dim, hid_dim):
            return nn.Sequential(
                nn.Linear(in_dim, hid_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hid_dim, in_dim),
                nn.LayerNorm(in_dim),
            )
        self.denoise_net = nn.Sequential(
            res_block(reduced_dim, reduced_dim * mlp_ratio),
            res_block(reduced_dim, reduced_dim * mlp_ratio),
            res_block(reduced_dim, reduced_dim * mlp_ratio),
            res_block(reduced_dim, reduced_dim * mlp_ratio),  # 4层，参数~50k，轻量
        )
        self.out_proj = nn.Linear(reduced_dim, traj_dim)  # 扁平输出后reshape

    def predict_noise(self, noisy_traj: Tensor, cond_emb: Tensor, t: Tensor) -> Tensor:
        bs_rm, T, _ = noisy_traj.shape
        # 时间嵌入广播
        t_emb = self.time_emb(t.float().unsqueeze(-1)).unsqueeze(1).repeat(1, T, 1)  # [bs_rm, T, reduced_dim]
        # 条件嵌入广播
        cond_emb_proj = self.cond_proj(cond_emb).unsqueeze(1).repeat(1, T, 1)  # [bs_rm, T, reduced_dim]
        # 拼接 & 投影（高效，无大tensor）
        input_emb = torch.cat([noisy_traj, cond_emb_proj, t_emb], dim=-1)  # [bs_rm, T, traj_dim + 2*reduced_dim]
        input_emb = self.input_proj(input_emb)  # [bs_rm, T, reduced_dim]
        # MLP去噪（序列独立，内存低）
        denoised = input_emb
        for block in self.denoise_net:
            residual = block(denoised)
            denoised = denoised + residual  # 残差连接
        # 输出噪声（reshape回[bs_rm, T, traj_dim]）
        pred_noise = self.out_proj(denoised)
        return pred_noise

    def sample_ddim(self, coarse_traj: Tensor, cond_emb: Tensor, steps: Optional[int] = None) -> Tensor:
        if steps is None:
            steps = self.refine_steps
        x = coarse_traj
        for i in range(steps):
            t = torch.full((x.shape[0],), steps - i - 1, device=x.device, dtype=torch.long)
            pred_noise = self.predict_noise(x, cond_emb, t)
            # DDIM更新（不变）
            alpha_cumprod_t = self.alphas_cumprod[t].view(-1, 1, 1)
            sqrt_one_minus_alpha_cumprod_t = torch.sqrt(1 - alpha_cumprod_t)
            x = (x - sqrt_one_minus_alpha_cumprod_t * pred_noise) / torch.sqrt(alpha_cumprod_t)
            if i < steps - 1:
                x += torch.sqrt(self.betas[t]).view(-1, 1, 1) * torch.randn_like(x)
            # 每步清缓存（可选，轻量）
            if i % 2 == 0:
                torch.cuda.empty_cache()
        return x

    def forward(
        self,
        coarse_traj: Tensor,
        q_emb: Tensor,
        r_emb: Tensor,  # [bs, R, dim]
        mode_probs: Tensor,
        training: bool = False,
    ) -> Tensor:
        bs, R, M, T, D = coarse_traj.shape
        # 展平处理（不变）
        coarse_traj = coarse_traj.reshape(bs * R * M, T, D)
        q_emb = q_emb.reshape(bs * R * M, -1)  # [bs*R*M, dim]
        # r_emb 广播到模式
        r_emb = r_emb.unsqueeze(2).repeat(1, 1, M, 1).reshape(bs * R * M, -1)  # [bs*R*M, dim]
        cond_emb = torch.cat([q_emb, r_emb], dim=-1)  # [bs*R*M, 2*dim]

        # DDIM采样精炼
        refined_traj = self.sample_ddim(coarse_traj, cond_emb)

        # 恢复形状：返回多模态精炼轨迹
        refined_traj = refined_traj.view(bs, R, M, T, D)
        return refined_traj


# 原PlanningDecoder（保持不变，作为基类）
class PlanningDecoder(nn.Module):
    def __init__(
        self,
        num_mode: int,
        decoder_depth: int,
        dim: int,
        num_heads: int,
        mlp_ratio: int,
        dropout: float,
        future_steps: int,
        yaw_constraint: bool = False,
        cat_x: bool = False,
    ) -> None:
        super().__init__()

        self.num_mode = num_mode
        self.future_steps = future_steps
        self.yaw_constraint = yaw_constraint
        self.cat_x = cat_x

        self.decoder_blocks = nn.ModuleList(
            [
                DecoderLayer(dim, num_heads, mlp_ratio, dropout)
                for _ in range(decoder_depth)
            ]
        )

        self.r_pos_emb = FourierEmbedding(3, dim, 64)
        self.r_encoder = PointsEncoder(6, dim)

        self.q_proj = nn.Linear(2 * dim, dim)

        self.m_emb = nn.Parameter(torch.Tensor(1, 1, num_mode, dim))
        self.m_pos = nn.Parameter(torch.Tensor(1, num_mode, dim))

        if self.cat_x:
            self.cat_x_proj = nn.Linear(2 * dim, dim)

        self.loc_head = MLPLayer(dim, 2 * dim, self.future_steps * 2)
        self.yaw_head = MLPLayer(dim, 2 * dim, self.future_steps * 2)
        self.vel_head = MLPLayer(dim, 2 * dim, self.future_steps * 2)
        self.pi_head = MLPLayer(dim, dim, 1)

        nn.init.normal_(self.m_emb, mean=0.0, std=0.01)
        nn.init.normal_(self.m_pos, mean=0.0, std=0.01)

    def forward(self, data: dict, enc_data: dict) -> tuple[Tensor, Tensor]:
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
        r_valid_mask = r_valid_mask.view(bs * R, P)
        r_feature = r_feature.reshape(bs * R, P, C)
        r_emb = self.r_encoder(r_feature, r_valid_mask).view(bs, R, -1)

        r_pos = torch.cat([r_position[:, :, 0], r_orientation[:, :, 0, None]], dim=-1)
        r_emb = r_emb + self.r_pos_emb(r_pos)

        # 新增：保存原始 r_emb（用于 refiner，[bs, R, dim]）
        r_emb_original = r_emb

        # 广播到 mode（仅用于 decoder）
        r_emb = r_emb.unsqueeze(2).repeat(1, 1, self.num_mode, 1)  # [bs, R, M, dim]

        m_emb = self.m_emb.repeat(bs, R, 1, 1)

        q = self.q_proj(torch.cat([r_emb, m_emb], dim=-1))

        for blk in self.decoder_blocks:
            q = blk(
                q,
                enc_emb,
                tgt_key_padding_mask=r_key_padding_mask,
                memory_key_padding_mask=enc_key_padding_mask,
                m_pos=self.m_pos,
            )
            assert torch.isfinite(q).all()

        if self.cat_x:
            x = enc_emb[:, 0].unsqueeze(1).unsqueeze(2).repeat(1, R, self.num_mode, 1)
            q = self.cat_x_proj(torch.cat([q, x], dim=-1))

        loc = self.loc_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        yaw = self.yaw_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        vel = self.vel_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        pi = self.pi_head(q).squeeze(-1)

        traj = torch.cat([loc, yaw, vel], dim=-1)

        return traj, pi, q, r_emb_original


# 增强版：集成轻量DiffusionRefiner
class EnhancedPlanningDecoder(PlanningDecoder):
    def __init__(
        self,
        num_mode: int,
        decoder_depth: int,
        dim: int,
        num_heads: int,
        mlp_ratio: int,
        dropout: float,
        future_steps: int,
        yaw_constraint: bool = False,
        cat_x: bool = False,
        use_refiner: bool = True,  # 新增：是否启用Diffusion精炼
        refine_steps: int = 4,    # 新增：精炼步数（实时性控制）
    ) -> None:
        super().__init__(
            num_mode, decoder_depth, dim, num_heads, mlp_ratio, dropout, future_steps, yaw_constraint, cat_x
        )
        self.use_refiner = use_refiner
        if use_refiner:
            self.refiner = DiffusionRefiner(
                traj_dim=6,
                future_steps=future_steps,
                dim=dim,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                refine_steps=refine_steps,
                reduced_dim=96,  # 启用轻量dim
            )

    def forward(self, data: dict, enc_data: dict, training: bool = False) -> tuple[Tensor, Tensor]:
        # 先用原Decoder生成粗轨迹
        traj, pi, q, r_emb = super().forward(data, enc_data)

        if not self.use_refiner:
            return traj, pi

        # 使用r_emb [bs, R, dim]作为条件（per-reference）
        refined_traj = self.refiner(traj, q, r_emb, pi, training=training)
        return refined_traj, pi
    
#no impression improve
from typing import Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# === 你原有的导入 ===
from ..layers.embedding import PointsEncoder
from ..layers.fourier_embedding import FourierEmbedding
from ..layers.mlp_layer import MLPLayer


# -----------------------------
# 轻量条件扩散（可微）模块
# -----------------------------
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor):
        half = self.dim // 2
        freqs = torch.exp(torch.linspace(math.log(1.0), math.log(10000.0), half, device=t.device))
        args = t.float().unsqueeze(-1) * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class TinyTransformer1D(nn.Module):
    """对时间维编码: 输入 [N, T, C] -> 输出 [N, T, C]"""
    def __init__(self, d_model=128, nhead=4, num_layers=3, dim_feedforward=256, dropout=0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, x):
        return self.encoder(x)


class CondTrajDiffuser(nn.Module):
    """
    条件扩散去噪器：预测 εθ(x_t, cond_ctx, cond_ref, t)
    x_t: [bs,R,M,T,d_ref]（通常 d_ref=4: x,y,cos,sin；或 d_ref=2: x,y）
    cond_ctx: enc_emb [bs, N_ctx, D]（场景/历史上下文）
    cond_ref: r_emb   [bs, R, M, D]（每个(R,M)对应的参考线聚合特征）
    """
    def __init__(self, state_dim=4, d_model=128, nhead=4, num_layers=3, ctx_dim=128, dropout=0.1):
        super().__init__()
        self.state_dim = state_dim
        self.in_proj   = nn.Linear(state_dim, d_model)
        self.time_emb  = SinusoidalTimeEmbedding(d_model)
        self.time_mlp  = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.ctx_proj  = nn.Linear(ctx_dim, d_model)
        self.ref_proj  = nn.Linear(ctx_dim, d_model)
        self.backbone  = TinyTransformer1D(d_model=d_model, nhead=nhead, num_layers=num_layers,
                                           dim_feedforward=4*d_model, dropout=dropout)
        self.out_proj  = nn.Linear(d_model, state_dim)

    def _fuse_condition(self, cond_ctx: torch.Tensor, cond_ref: torch.Tensor) -> torch.Tensor:
        # mean-pool enc_emb + proj(ref) 的简单加性融合
        bs, R, M, D = cond_ref.shape
        ctx = self.ctx_proj(cond_ctx.mean(dim=1))                 # [bs, C]
        ref = self.ref_proj(cond_ref).view(bs*R*M, -1)            # [bs*R*M, C]
        ctx = ctx[:, None, :].repeat(1, R*M, 1).reshape(bs*R*M, -1)
        return ref + ctx                                          # [bs*R*M, C]

    def forward(self, x_t, cond_ctx, cond_ref, t):
        bs, R, M, T, d = x_t.shape
        assert d == self.state_dim
        x = x_t.view(bs*R*M, T, d)
        h = self.in_proj(x)

        if t.dim() == 1:  # [bs] -> [bs*R*M]
            t = t[:, None].repeat(1, R*M).view(bs*R*M)
        te = self.time_mlp(self.time_emb(t))                     # [N,C]
        h = h + te[:, None, :]

        ce = self._fuse_condition(cond_ctx, cond_ref)            # [N,C]
        h = h + ce[:, None, :]

        h = self.backbone(h)
        eps_hat = self.out_proj(h)                               # [N,T,d]
        return eps_hat.view(bs, R, M, T, d)


def make_beta_schedule(T: int, beta_start=1e-4, beta_end=2e-2, device="cpu"):
    betas = torch.linspace(beta_start, beta_end, T, device=device)  # [T]
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)                   # \bar{α}_t
    return betas, alphas, alphas_cumprod


def ddim_step_differentiable(x_t, t, t_prev, eps_hat, alphas_cumprod):
    """
    可微 DDIM 更新（η=0），允许端到端反传。
    x_t: [bs,R,M,T,d] at time t
    return: x_{t_prev}, x0_pred
    """
    # 注意：t / t_prev 是 Python int（同一全局步），这里用标量索引，不会阻断梯度
    ac_t = alphas_cumprod[t]                     # 标量 tensor
    ac_s = alphas_cumprod[t_prev] if t_prev >= 0 else x_t.new_tensor(1.0)

    x0_pred = (x_t - (1 - ac_t).sqrt() * eps_hat) / ac_t.sqrt()
    dir_xt  = (1 - ac_s).sqrt() * eps_hat
    x_prev  = ac_s.sqrt() * x0_pred + dir_xt
    return x_prev, x0_pred


# -----------------------------
# 你原有的 DecoderLayer 保持不变
# -----------------------------
class DecoderLayer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, dropout) -> None:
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
        bs, R, M, D = tgt.shape
        tgt = tgt.transpose(1, 2).reshape(bs * M, R, D)
        tgt2 = self.norm1(tgt)
        tgt2 = self.r2r_attn(tgt2, tgt2, tgt2, key_padding_mask=tgt_key_padding_mask.repeat(M, 1))[0]
        tgt = tgt + self.dropout1(tgt2)

        tgt_tmp = tgt.reshape(bs, M, R, D).transpose(1, 2).reshape(bs * R, M, D)
        tgt_valid_mask = ~tgt_key_padding_mask.reshape(-1)
        tgt_valid = tgt_tmp[tgt_valid_mask]
        tgt2_valid = self.norm2(tgt_valid)
        tgt2_valid, _ = self.m2m_attn(tgt2_valid + m_pos, tgt2_valid + m_pos, tgt2_valid)
        tgt_valid = tgt_valid + self.dropout2(tgt2_valid)
        tgt = torch.zeros_like(tgt_tmp)
        tgt[tgt_valid_mask] = tgt_valid

        tgt = tgt.reshape(bs, R, M, D).view(bs, R * M, D)
        tgt2 = self.norm3(tgt)
        tgt2 = self.cross_attn(tgt2, memory, memory, key_padding_mask=memory_key_padding_mask)[0]

        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm4(tgt)
        tgt2 = self.ffn(tgt2)
        tgt = tgt + self.dropout3(tgt2)
        tgt = tgt.reshape(bs, R, M, D)
        return tgt


# -----------------------------
# E2E 集成的 PlanningDecoder
# -----------------------------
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
        yaw_constraint=False,
        cat_x=False,
        # === 新增：E2E diffusion 开关与参数 ===
        enable_diffusion: bool = True,       # 启用扩散
        e2e_train: bool = True,              # 训练阶段也启用（端到端）
        refine_state_dim: int = 4,           # 细化前几维，默认 [x,y,cos,sin]
        ddim_steps: int = 4,                 # 建议 2–4 步，E2E 最稳
        T_diff: int = 80,                    # 时间表长度
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        diff_d_model: int = 128,
        diff_nhead: int = 4,
        diff_layers: int = 2,
        diff_ctx_dim: int = None,
        diff_dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.num_mode = num_mode
        self.future_steps = future_steps
        self.yaw_constraint = yaw_constraint
        self.cat_x = cat_x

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

        self.loc_head = MLPLayer(dim, 2 * dim, self.future_steps * 2)
        self.yaw_head = MLPLayer(dim, 2 * dim, self.future_steps * 2)
        self.vel_head = MLPLayer(dim, 2 * dim, self.future_steps * 2)
        self.pi_head  = MLPLayer(dim, dim, 1)

        nn.init.normal_(self.m_emb, mean=0.0, std=0.01)
        nn.init.normal_(self.m_pos, mean=0.0, std=0.01)

        # ===== 新增：Diffusion Refiner（E2E 可微） =====
        self.enable_diffusion = enable_diffusion
        self.e2e_train = e2e_train
        self.refine_state_dim = refine_state_dim
        self.ddim_steps = ddim_steps

        if self.enable_diffusion:
            ctx_dim = diff_ctx_dim or dim
            self.diffuser = CondTrajDiffuser(
                state_dim=refine_state_dim,
                d_model=diff_d_model, nhead=diff_nhead, num_layers=diff_layers,
                ctx_dim=ctx_dim, dropout=diff_dropout
            )
            betas, alphas, acp = make_beta_schedule(T=T_diff, beta_start=beta_start, beta_end=beta_end, device="cpu")
            self.register_buffer("betas", betas)
            self.register_buffer("alphas", alphas)
            self.register_buffer("alphas_cumprod", acp)
            self.T_diff = T_diff
        else:
            self.diffuser = None

    def _ddim_e2e_refine(self, x_base, cond_ctx, cond_ref):
        """
        可微 DDIM 残差细化（η=0）：允许反传到 diffuser 与上游 encoder/decoder。
        x_base: [bs,R,M,T,d_ref]
        """
        if self.ddim_steps <= 0:
            return x_base
        device = x_base.device
        bs = x_base.size(0)
        # 均匀时间表（全局同步，保证稳定）
        times = torch.linspace(self.T_diff - 1, 0, steps=self.ddim_steps, device=device, dtype=torch.long)
        x = x_base
        for i, cur_t in enumerate(times):
            cur_t = int(cur_t.item())
            prev_t = int(times[i + 1].item()) if i < len(times) - 1 else -1
            t_batch = torch.full((bs,), cur_t, device=device, dtype=torch.long)
            eps_hat = self.diffuser(x, cond_ctx, cond_ref, t_batch)  # 可微
            x, _ = ddim_step_differentiable(x, cur_t, prev_t, eps_hat, self.alphas_cumprod)
        return x

    def forward(self, data, enc_data):
        enc_emb = enc_data["enc_emb"]                         # [bs, N_ctx, D]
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
        r_feature_flat = r_feature.reshape(bs * R, P, C)
        r_emb = self.r_encoder(r_feature_flat, r_valid_mask_flat).view(bs, R, -1)

        r_pos = torch.cat([r_position[:, :, 0], r_orientation[:, :, 0, None]], dim=-1)
        r_emb = r_emb + self.r_pos_emb(r_pos)                # [bs, R, D]

        r_emb = r_emb.unsqueeze(2).repeat(1, 1, self.num_mode, 1)  # [bs, R, M, D]
        m_emb = self.m_emb.repeat(bs, R, 1, 1)

        q = self.q_proj(torch.cat([r_emb, m_emb], dim=-1))

        for blk in self.decoder_blocks:
            q = blk(
                q, enc_emb,
                tgt_key_padding_mask=r_key_padding_mask,
                memory_key_padding_mask=enc_key_padding_mask,
                m_pos=self.m_pos,
            )
            if not torch.isfinite(q).all():
                print("q contains nan/inf:", q)
                print("max:", q.max().item(), "min:", q.min().item())
            assert torch.isfinite(q).all()

        if self.cat_x:
            x = enc_emb[:, 0].unsqueeze(1).unsqueeze(2).repeat(1, R, self.num_mode, 1)
            q = self.cat_x_proj(torch.cat([q, x], dim=-1))

        loc = self.loc_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        yaw = self.yaw_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        vel = self.vel_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        pi  = self.pi_head(q).squeeze(-1)

        traj6 = torch.cat([loc, yaw, vel], dim=-1)           # [bs,R,M,T,6]

        # ====== E2E：在 forward 末端做可微细化，并让损失直接作用在 refined 上 ======
        if self.enable_diffusion and (self.training or self.e2e_train):
            # 细化前 refine_state_dim 维（默认 [x,y,cos,sin]）
            traj_ref = self._ddim_e2e_refine(traj6[..., :self.refine_state_dim], enc_emb, r_emb)
            traj6 = traj6.clone()
            traj6[..., :self.refine_state_dim] = traj_ref  # 用 refined 覆盖

        return traj6, pi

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
    改进版：跨注意力 + Ref-FiLM + CFG
    x_t:      [B,R,M,T,d_ref]
    cond_ctx: enc_emb [B, N_ctx, D]          （来自编码器）
    cond_ref: r_emb   [B, R, M, D]           （每个 (R,M) 的参考线/模态特征）
    enc_mask: enc_key_padding_mask [B, N_ctx]  -> True 表示要mask
    """
    def __init__(self,
                 state_dim=4,
                 d_model=128,
                 nhead=4,
                 num_layers=3,
                 ctx_dim=128,
                 dropout=0.1,
                 cfg_p_drop=0.15):   # 训练期丢条件的概率
        super().__init__()
        self.state_dim = state_dim
        self.cfg_p_drop = cfg_p_drop

        # 输入与时间
        self.in_proj  = nn.Linear(state_dim, d_model)
        self.time_emb = SinusoidalTimeEmbedding(d_model)
        self.time_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

        # 时间维位置编码（可学习）
        self.t_pos = nn.Parameter(torch.zeros(1, 1024, d_model))  # 支持最多T=1024，够用
        nn.init.trunc_normal_(self.t_pos, std=0.02)

        # 上下文 K/V 投影
        self.ctx_k = nn.Linear(ctx_dim, d_model)
        self.ctx_v = nn.Linear(ctx_dim, d_model)

        # 参考线/模态调制（FiLM）
        self.ref_to_gamma = nn.Linear(ctx_dim, d_model)
        self.ref_to_beta  = nn.Linear(ctx_dim, d_model)

        # 跨注意力（时间步 Query → enc_emb K/V）
        self.q_proj = nn.Linear(d_model, d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)

        # 主干时间 Transformer
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4*d_model,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.backbone = nn.TransformerEncoder(layer, num_layers=num_layers)

        self.out_proj = nn.Linear(d_model, state_dim)

    def _maybe_drop_condition(self, cond_ctx, cond_ref, enc_mask, train: bool):
        """训练期按概率丢条件（CFG）；推理期不丢。"""
        if not train or self.cfg_p_drop <= 0:
            return cond_ctx, cond_ref, enc_mask, False
        if torch.rand(1).item() > self.cfg_p_drop:
            return cond_ctx, cond_ref, enc_mask, False
        # 丢条件：置零，不改形状
        z_ctx = torch.zeros_like(cond_ctx)
        z_ref = torch.zeros_like(cond_ref)
        # enc_mask 保留（全mask也可，这里保留更稳）
        return z_ctx, z_ref, enc_mask, True

    def forward(self, x_t, cond_ctx, cond_ref, t, enc_mask=None, guidance_w: float = 0.0, train_mode: bool = True):
        """
        guidance_w: 推理时可>0启用CFG (epsilon_cfg = eps(c) * (1+w) - eps(null) * w)
        enc_mask:   [B, N_ctx]，True=mask
        """
        B, R, M, T, d = x_t.shape
        assert d == self.state_dim
        N = B * R * M

        x = x_t.view(N, T, d)
        h = self.in_proj(x)

        # 时间embedding + learned t-pos
        if t.dim() == 1:              # [B] -> [N]
            t = t[:, None].repeat(1, R*M).view(N)
        te = self.time_mlp(self.time_emb(t))               # [N,C]
        h = h + te[:, None, :] + self.t_pos[:, :T, :]

        # -------- CFG 分支 --------
        # 主分支（有条件）
        cond_ctx_c, cond_ref_c, enc_mask_c, _ = self._maybe_drop_condition(cond_ctx, cond_ref, enc_mask, train=train_mode)
        # null 分支（无条件，用于推理 CFG）
        cond_ctx_u = torch.zeros_like(cond_ctx)
        cond_ref_u = torch.zeros_like(cond_ref)
        enc_mask_u = enc_mask

        def attend_once(cond_ctx_, cond_ref_, enc_mask_):
            # K/V
            k = self.ctx_k(cond_ctx_)      # [B, N_ctx, C]
            v = self.ctx_v(cond_ctx_)      # [B, N_ctx, C]
            k = k.repeat_interleave(R*M, dim=0)   # [N, N_ctx, C]
            v = v.repeat_interleave(R*M, dim=0)

            # Query
            q = self.q_proj(h)                   # [N, T, C]

            # mask -> attn_mask / key_padding_mask
            if enc_mask_ is not None:
                kpm = enc_mask_.repeat_interleave(R*M, dim=0)  # [N, N_ctx] True=mask
            else:
                kpm = None

            # Cross-Attn
            h_ca = self.cross_attn(q, k, v, key_padding_mask=kpm)[0]  # [N,T,C]

            # Ref-FiLM（逐 (R,M) 调制）
            ref = cond_ref_.view(N, -1)                         # [N, D]
            gamma = self.ref_to_gamma(ref)[:, None, :]          # [N,1,C]
            beta  = self.ref_to_beta(ref)[:, None, :]           # [N,1,C]
            h_mod = (1.0 + gamma) * h_ca + beta

            # 再走时间 Transformer
            return self.backbone(h_mod)

        h_c = attend_once(cond_ctx_c, cond_ref_c, enc_mask_c)   # 有条件
        if guidance_w > 0.0 and not train_mode:
            with torch.no_grad():
                h_u = attend_once(cond_ctx_u, cond_ref_u, enc_mask_u)  # 无条件
            h_final = (1.0 + guidance_w) * h_c - guidance_w * h_u
        else:
            h_final = h_c

        eps_hat = self.out_proj(h_final).view(B, R, M, T, d)
        return eps_hat


def make_beta_schedule(T:int, s:float=0.008, device="cpu"):
    steps = torch.arange(T+1, device=device, dtype=torch.float32)
    f = lambda t: torch.cos(((t/T + s) / (1+s)) * math.pi/2)**2
    abar = f(steps) / f(torch.tensor(0.0, device=device))
    abar = abar / abar[0]
    alphas_cumprod = abar[1:]  # [T]
    alphas = torch.cat([alphas_cumprod[:1], alphas_cumprod[1:] / alphas_cumprod[:-1]], dim=0)
    betas  = 1.0 - alphas
    return betas.clamp(1e-5, 0.999), alphas, alphas_cumprod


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
            nn.ReLU(inplace=False),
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
        ddim_steps: int = 2,                 # 建议 2–4 步，E2E 最稳
        T_diff: int = 20,                    # 时间表长度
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
            # __init__ 里，构造 diffuser 之后
            dev = next(self.parameters()).device
            betas, alphas, acp = make_beta_schedule(T=T_diff, device=dev)
            self.register_buffer("betas", betas)
            self.register_buffer("alphas", alphas)
            self.register_buffer("alphas_cumprod", acp)
            self.T_diff = T_diff
        else:
            self.diffuser = None

    def _ddim_e2e_refine(self, x_base, cond_ctx, cond_ref, enc_mask,
                     guidance_w: float = 0.0, train_mode: bool = True):
        """
        可微 DDIM（η=0） with Cross-Attn + CFG
        x_base:   [B,R,M,T,d_ref]
        enc_mask: [B, N_ctx] True=mask
        """
        if self.ddim_steps <= 0:
            return x_base

        device = x_base.device
        B = x_base.size(0)
        is_train = self.training and train_mode
        gw = 0.0 if is_train else guidance_w  # 训练期关 CFG，推理期启用传入的 guidance_w

        # 构造严格递减、无重复的时间索引
        times_f = torch.linspace(self.T_diff - 1, 0, steps=self.ddim_steps, device=device)
        times = torch.unique_consecutive(times_f.round().long())

        x = x_base
        for i, cur_t in enumerate(times):
            cur_t  = int(cur_t.item())
            prev_t = int(times[i + 1].item()) if i < len(times) - 1 else -1
            t_batch = torch.full((B,), cur_t, device=device, dtype=torch.long)

            # 仅最后一步参与梯度；其余步 no_grad，并在步后 detach 彻底切断计算图
            if i < len(times) - 1 and is_train:
                with torch.no_grad():
                    eps_hat = self.diffuser(
                        x, cond_ctx, cond_ref, t_batch,
                        enc_mask=enc_mask, guidance_w=gw, train_mode=False
                    )
                    x, _ = ddim_step_differentiable(x, cur_t, prev_t, eps_hat, self.alphas_cumprod)
                x = x.detach()
            else:
                eps_hat = self.diffuser(
                    x, cond_ctx, cond_ref, t_batch,
                    enc_mask=enc_mask, guidance_w=gw, train_mode=is_train
                )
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
            assert torch.isfinite(q).all()

        if self.cat_x:
            x = enc_emb[:, 0].unsqueeze(1).unsqueeze(2).repeat(1, R, self.num_mode, 1)
            q = self.cat_x_proj(torch.cat([q, x], dim=-1))

        loc = self.loc_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        yaw = self.yaw_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        vel = self.vel_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        pi  = self.pi_head(q).squeeze(-1)

        traj6 = torch.cat([loc, yaw, vel], dim=-1)           # [bs,R,M,T,6]

        # ====== E2E 可微细化 ======
        # 1) 扩散细化：用函数式重组替代切片原地赋值
        if self.enable_diffusion and (self.training or self.e2e_train):
            use_guidance = (not self.training)
            guidance_w   = (1.5 if use_guidance else 0.0)

            valid_R = (~r_key_padding_mask).float()[:, :, None, None, None]  # [B,R,1,1,1]

            x_base = traj6[..., :self.refine_state_dim]
            x_ref  = self._ddim_e2e_refine(
                x_base, enc_emb, r_emb, enc_key_padding_mask,
                guidance_w=guidance_w, train_mode=self.training
            )
            refined_prefix = x_base*(1.0 - valid_R) + x_ref*valid_R

            # ★ 不做切片写回，直接重组新张量
            tail = traj6[..., self.refine_state_dim:]           # [B,R,M,T, 6-refine_state_dim]
            traj6 = torch.cat([refined_prefix, tail], dim=-1)

            # NaN/Inf 检查
            assert torch.isfinite(traj6).all(), "NaN/Inf after diffusion refine"

        # 2) cos/sin 归一化：同样用重组
        yaw_unit = F.normalize(traj6[..., 2:4].contiguous(), dim=-1, eps=1e-6)
        traj6 = torch.cat([traj6[..., :2], yaw_unit, traj6[..., 4:]], dim=-1)

        # 二次检查
        assert torch.isfinite(traj6).all(), "NaN/Inf after yaw normalization"
        return traj6, pi
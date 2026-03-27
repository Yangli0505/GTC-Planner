from typing import Optional, Tuple
# train is nan can't finished
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# ==== 复用你现有的模块 ====
from ..layers.embedding import PointsEncoder
from ..layers.fourier_embedding import FourierEmbedding
from ..layers.mlp_layer import MLPLayer


# =========================
# ===== 基础工具模块 ======
# =========================

class SinusoidalTimeEmbedding(nn.Module):
    """标准扩散用时间步编码（固定版），维度 dim。"""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: Tensor) -> Tensor:
        """
        t: (B,) 或 (B,1) 的整数时间步
        return: (B, dim)
        """
        if t.dim() == 1:
            t = t.unsqueeze(-1)  # (B,1)
        half = self.dim // 2
        freqs = torch.exp(
            torch.arange(half, device=t.device, dtype=t.dtype) * (-torch.log(torch.tensor(10000.0, device=t.device, dtype=t.dtype)) / (half - 1 + 1e-8))
        )  # (half,)
        args = t * freqs  # (B,1) * (half,) -> (B,half)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (B, dim)
        if emb.shape[-1] < self.dim:
            # 若 dim 为奇数，补一维 0
            pad = torch.zeros((emb.shape[0], self.dim - emb.shape[-1]), device=emb.device, dtype=emb.dtype)
            emb = torch.cat([emb, pad], dim=-1)
        return emb


class FiLM(nn.Module):
    """对通道维做 FiLM 调制：y = gamma * x + beta"""
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim * 2)
        )

    def forward(self, cond: Tensor) -> Tuple[Tensor, Tensor]:
        """
        cond: (B, in_dim)
        return: gamma, beta each (B, out_dim)
        """
        h = self.net(cond)
        gamma, beta = h.chunk(2, dim=-1)
        return gamma, beta


class TemporalBlock(nn.Module):
    """
    简化 1D ResNet block：Conv1d + GN + SiLU + Conv1d，加入时间步 + 条件 FiLM 调制。
    输入/输出: (B, C, T)
    """
    def __init__(self, channels: int, cond_dim: int, time_dim: int, groups: int = 8, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.norm2 = nn.GroupNorm(groups, channels)

        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, channels)
        )
        self.film = FiLM(cond_dim, hidden=max(64, cond_dim), out_dim=channels)

    def forward(self, x: Tensor, t_emb: Tensor, cond: Tensor) -> Tensor:
        """
        x: (B, C, T)
        t_emb: (B, time_dim)
        cond: (B, cond_dim)
        """
        B, C, T = x.shape
        h = self.conv1(x)
        h = self.norm1(h)
        # 注入时间
        t_proj = self.time_mlp(t_emb).unsqueeze(-1)  # (B,C,1)
        h = h + t_proj
        h = F.silu(h)
        h = self.conv2(h)
        h = self.norm2(h)

        # FiLM 条件
        gamma, beta = self.film(cond)  # (B,C),(B,C)
        gamma = gamma.unsqueeze(-1)    # (B,C,1)
        beta = beta.unsqueeze(-1)      # (B,C,1)
        h = gamma * h + beta

        return F.silu(h + x)


class TrajEncoder(nn.Module):
    """
    把粗轨迹 x_coarse(t,6) 编码成通道特征，用于作为条件的一部分（Refine 模式尤其有效）。
    输入: (B, T, Cx) -> 输出 (B, C, T)
    """
    def __init__(self, in_dim: int, out_channels: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_channels)
        self.block = TemporalBlock(out_channels, cond_dim=out_channels, time_dim=out_channels)  # 这里 cond/time 仅作占位，不在 encode 阶段用
        # 为简单起见，encode 阶段只用一层线性+激活
    def forward(self, x_tc: Tensor) -> Tensor:
        """
        x_tc: (B, T, in_dim)
        return: (B, C, T)
        """
        h = self.proj(x_tc)              # (B,T,C)
        h = F.silu(h).transpose(1, 2)    # (B,C,T)
        return h


class SimpleTemporalUNet(nn.Module):
    """
    轻量 1D UNet，用于预测噪声 epsilon（或 v-pred）。
    输入:  noisy 轨迹 (B, T, traj_dim)
    条件: cond_embed (B, cond_dim)，可包含 enc_global + r_emb + m_pos (+ coarse_feat 池化)
         以及 coarse_feat_map: (B, Cc, T) 可与输入拼接
    输出:  与输入同形状的 eps 预测
    """
    def __init__(self, traj_dim: int, base_channels: int, cond_dim: int, time_dim: int):
        super().__init__()
        C = base_channels
        self.in_proj = nn.Linear(traj_dim, C)

        self.tb1 = TemporalBlock(C, cond_dim, time_dim)
        self.tb2 = TemporalBlock(C, cond_dim, time_dim)
        self.tb3 = TemporalBlock(C, cond_dim, time_dim)

        self.out_proj = nn.Linear(C, traj_dim)

    def forward(self, x: Tensor, t_emb: Tensor, cond_embed: Tensor) -> Tensor:
        """
        x: (B, T, traj_dim)
        t_emb: (B, time_dim)
        cond_embed: (B, cond_dim)
        """
        h = self.in_proj(x)              # (B,T,C)
        h = h.transpose(1, 2)            # (B,C,T)
        h = self.tb1(h, t_emb, cond_embed)
        h = self.tb2(h, t_emb, cond_embed)
        h = self.tb3(h, t_emb, cond_embed)
        h = h.transpose(1, 2)            # (B,T,C)
        eps = self.out_proj(h)           # (B,T,traj_dim)
        return eps


class TrajDiffusionRefiner(nn.Module):
    """
    轨迹空间条件扩散（推理阶段）。支持 'refine' 和 'resample' 两种模式。
    - refine: 模型学习 residual 的噪声，输出 coarse + δ̂
    - resample: 直接在轨迹空间采样 x̂₀
    """
    def __init__(
        self,
        traj_dim: int = 6,            # [loc(2), yaw(2), vel(2)]
        time_embed_dim: int = 128,
        cond_embed_dim: int = 512,    # enc_global + r_emb + m_pos (+ 可再扩展)
        base_channels: int = 256,
        num_steps: int = 12,          # 采样步数（推理）
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        diffusion_mode: str = "refine"  # 'refine' | 'resample'
    ):
        super().__init__()
        assert diffusion_mode in ["refine", "resample"]
        self.traj_dim = traj_dim
        self.num_steps = num_steps
        self.diffusion_mode = diffusion_mode

        # 线性 beta schedule（可替换为 cosine）
        betas = torch.linspace(beta_start, beta_end, num_steps).float()
        alphas = 1.0 - betas
        alphas_cum = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cum", alphas_cum)

        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim)
        # 把 cond_embed_dim 压到与 UNet 期望一致
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_embed_dim, base_channels),
            nn.SiLU(),
            nn.Linear(base_channels, base_channels)
        )
        self.model = SimpleTemporalUNet(
            traj_dim=traj_dim,
            base_channels=base_channels,
            cond_dim=base_channels,
            time_dim=time_embed_dim
        )

    @torch.no_grad()
    def sample(
        self,
        cond_embed: Tensor,        # (B, cond_embed_dim) 已经拼好 enc_global + r_emb + m_pos (+ 可再加)
        x_coarse: Optional[Tensor],# (B, T, traj_dim)，refine 模式使用
        T: int,                    # 轨迹步数
    ) -> Tensor:
        """
        返回: x_hat0 (B, T, traj_dim)
        """
        B = cond_embed.shape[0]
        device = cond_embed.device
        cond = self.cond_proj(cond_embed)  # (B, C)

        if self.diffusion_mode == "refine":
            assert x_coarse is not None, "refine 模式需要提供 x_coarse"
            # 对 residual δ 扩散：初始化为纯噪声
            x = torch.randn(B, T, self.traj_dim, device=device)
        else:
            # 直接在轨迹空间采样
            x = torch.randn(B, T, self.traj_dim, device=device)

        for i in reversed(range(self.num_steps)):
            t = torch.full((B,), i, device=device, dtype=torch.long)
            t_emb = self.time_embed(t)                # (B, time_dim)

            if self.diffusion_mode == "refine":
                # 模型预测的是 residual 的噪声 eps
                # 将当前“noisy residual” 传入
                eps = self.model(x, t_emb, cond)      # (B,T,D)
                # DDIM 风格更新（确定性）
                alpha_t = self.alphas[i]
                alpha_bar_t = self.alphas_cum[i]
                # 预测 x0_res (residual 的 x0)
                x0_res = (x - torch.sqrt(1 - alpha_bar_t) * eps) / torch.sqrt(alpha_bar_t + 1e-8)
                if i > 0:
                    alpha_bar_prev = self.alphas_cum[i - 1]
                else:
                    alpha_bar_prev = torch.tensor(1.0, device=device, dtype=x.dtype)
                # DDIM 确定性更新
                x = torch.sqrt(alpha_bar_prev) * x0_res + torch.sqrt(1 - alpha_bar_prev) * eps
            else:
                # resample: 直接在轨迹空间预测噪声 eps
                eps = self.model(x, t_emb, cond)
                alpha_t = self.alphas[i]
                alpha_bar_t = self.alphas_cum[i]
                x0 = (x - torch.sqrt(1 - alpha_bar_t) * eps) / torch.sqrt(alpha_bar_t + 1e-8)
                if i > 0:
                    alpha_bar_prev = self.alphas_cum[i - 1]
                else:
                    alpha_bar_prev = torch.tensor(1.0, device=device, dtype=x.dtype)
                x = torch.sqrt(alpha_bar_prev) * x0 + torch.sqrt(1 - alpha_bar_prev) * eps

        if self.diffusion_mode == "refine":
            # 输出 = x_coarse + δ̂
            return x_coarse + x
        else:
            return x


# ===========================
# ===== 原 Decoder 模块 =====
# ===========================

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
        """
        tgt: (bs, R, M, dim)
        tgt_key_padding_mask: (bs, R)
        """
        bs, R, M, D = tgt.shape

        # r2r attention (按 R)
        tgt = tgt.transpose(1, 2).reshape(bs * M, R, D)
        tgt2 = self.norm1(tgt)
        tgt2 = self.r2r_attn(tgt2, tgt2, tgt2, key_padding_mask=tgt_key_padding_mask.repeat(M, 1))[0]
        tgt = tgt + self.dropout1(tgt2)

        # m2m attention (按 M)
        tgt_tmp = tgt.reshape(bs, M, R, D).transpose(1, 2).reshape(bs * R, M, D)
        tgt_valid_mask = ~tgt_key_padding_mask.reshape(-1)
        tgt_valid = tgt_tmp[tgt_valid_mask]
        tgt2_valid = self.norm2(tgt_valid)
        # 这里把 m_pos 当作可学习位置编码加到 q,k 上
        tgt2_valid, _ = self.m2m_attn(tgt2_valid + m_pos, tgt2_valid + m_pos, tgt2_valid)
        tgt_valid = tgt_valid + self.dropout2(tgt2_valid)
        tgt = torch.zeros_like(tgt_tmp)
        tgt[tgt_valid_mask] = tgt_valid

        # cross attention (对 encoder memory)
        tgt = tgt.reshape(bs, R, M, D).view(bs, R * M, D)
        tgt2 = self.norm3(tgt)
        tgt2 = self.cross_attn(tgt2, memory, memory, key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)

        # FFN
        tgt2 = self.norm4(tgt)
        tgt2 = self.ffn(tgt2)
        tgt = tgt + self.dropout3(tgt2)
        tgt = tgt.reshape(bs, R, M, D)

        return tgt


# ============================================
# ===== 引入条件扩散的 PlanningDecoder ======
# ============================================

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
        yaw_constraint: bool = False,
        cat_x: bool = False,
        # ====== 新增：扩散相关配置 ======
        use_diffusion: bool = True,
        diffusion_mode: str = "refine",          # 'refine' | 'resample'
        diffusion_steps: int = 12,               # 采样步数（推理）
        diffusion_channels: int = 256,
        diffusion_time_dim: int = 128,
    ) -> None:
        super().__init__()

        self.num_mode = num_mode
        self.future_steps = future_steps
        self.yaw_constraint = yaw_constraint
        self.cat_x = cat_x
        self.use_diffusion = use_diffusion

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

        # ====== 新增：条件扩散模块 ======
        cond_embed_dim = dim   # 将 enc_global 与 r_emb、m_pos 投到统一维度后再拼接
        self.enc_pool = nn.Linear(dim, dim)  # 对 enc_emb 做轻量 pooling (mean -> linear)
        self.r_to_cond = nn.Identity()       # r_emb 已是 dim
        self.mpos_to_cond = nn.Linear(dim, dim)

        # 最终 cond_embed = enc_global(dim) + r_emb(dim) + m_pos(dim) => 3*dim
        self.cond_fuse = nn.Sequential(
            nn.Linear(dim * 3, diffusion_channels),
            nn.SiLU(),
            nn.Linear(diffusion_channels, diffusion_channels)
        )

        self.diff_refiner = TrajDiffusionRefiner(
            traj_dim=6,
            time_embed_dim=diffusion_time_dim,
            cond_embed_dim=diffusion_channels,
            base_channels=diffusion_channels,
            num_steps=diffusion_steps,
            diffusion_mode=diffusion_mode
        )

    def _build_reference_embedding(self, data):
        r_position     = data["reference_line"]["position"]     # (bs,R,P,2)
        r_vector       = data["reference_line"]["vector"]       # (bs,R,P,2)
        r_orientation  = data["reference_line"]["orientation"]  # (bs,R,P)
        r_valid_mask   = data["reference_line"]["valid_mask"]   # (bs,R,P)
        r_key_padding_mask = ~r_valid_mask.any(-1)              # (bs,R)

        r_feature = torch.cat(
            [
                r_position - r_position[..., 0:1, :2],
                r_vector,
                torch.stack([r_orientation.cos(), r_orientation.sin()], dim=-1),
            ],
            dim=-1,  # -> 6
        )

        bs, R, P, C = r_feature.shape
        r_valid_mask_flat = r_valid_mask.view(bs * R, P)
        r_feature_flat    = r_feature.reshape(bs * R, P, C)
        r_emb = self.r_encoder(r_feature_flat, r_valid_mask_flat).view(bs, R, -1)  # (bs,R,dim)

        # 位置嵌入（取首点）
        r_pos = torch.cat([r_position[:, :, 0], r_orientation[:, :, 0, None]], dim=-1)  # (bs,R,3)
        r_emb = r_emb + self.r_pos_emb(r_pos)  # (bs,R,dim)
        return r_emb, r_key_padding_mask

    def _build_queries(self, r_emb, bs: int, R: int):
        r_emb = r_emb.unsqueeze(2).repeat(1, 1, self.num_mode, 1)   # (bs,R,M,dim)
        m_emb = self.m_emb.repeat(bs, R, 1, 1)                      # (bs,R,M,dim)
        q = self.q_proj(torch.cat([r_emb, m_emb], dim=-1))          # (bs,R,M,dim)
        return q

    def _build_cond_embed(self, enc_emb: Tensor, r_emb: Tensor) -> Tensor:
        """
        enc_emb: (bs, N_mem, dim)
        r_emb:   (bs, R, dim)
        return cond for each (bs,R,M): (bs,R,M, Ccond)
        """
        bs, R, _ = r_emb.shape
        # enc_global: mean pool -> linear
        enc_global = enc_emb.mean(dim=1)                 # (bs, dim)
        enc_global = self.enc_pool(enc_global)           # (bs, dim)

        # m_pos expand
        mpos = self.m_pos.expand(bs, -1, -1)             # (bs, M, dim)
        mpos_cond = self.mpos_to_cond(mpos)              # (bs, M, dim)

        # fuse to (bs,R,M, Ccond)
        enc_global_exp = enc_global[:, None, None, :].expand(bs, R, self.num_mode, -1)  # (bs,R,M,dim)
        r_emb_exp      = r_emb[:, :, None, :].expand(bs, R, self.num_mode, -1)          # (bs,R,M,dim)
        mpos_exp       = mpos_cond[:, None, :, :].expand(bs, R, self.num_mode, -1)      # (bs,R,M,dim)

        cond = torch.cat([enc_global_exp, r_emb_exp, mpos_exp], dim=-1)  # (bs,R,M, 3*dim)
        cond = self.cond_fuse(cond)                                      # (bs,R,M, Ccond)
        return cond

    def forward(self, data, enc_data):
        enc_emb = enc_data["enc_emb"]                       # (bs, N_mem, dim)
        enc_key_padding_mask = enc_data["enc_key_padding_mask"]

        # 1) 参考线编码
        r_emb, r_key_padding_mask = self._build_reference_embedding(data)   # (bs,R,dim), (bs,R)
        bs, R, D = r_emb.shape

        # 2) 构造查询（R×M）
        q = self._build_queries(r_emb, bs, R)               # (bs,R,M,dim)

        # 3) decoder 堆叠
        for blk in self.decoder_blocks:
            q = blk(
                q,
                enc_emb,
                tgt_key_padding_mask=r_key_padding_mask,
                memory_key_padding_mask=enc_key_padding_mask,
                m_pos=self.m_pos,
            )
            assert torch.isfinite(q).all()

        # 可选拼 global token
        if self.cat_x:
            x = enc_emb[:, 0].unsqueeze(1).unsqueeze(2).repeat(1, R, self.num_mode, 1)
            q = self.cat_x_proj(torch.cat([q, x], dim=-1))  # (bs,R,M,dim)

        # 4) 轨迹头
        loc = self.loc_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        yaw = self.yaw_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        vel = self.vel_head(q).view(bs, R, self.num_mode, self.future_steps, 2)
        pi  = self.pi_head(q).squeeze(-1)  # (bs,R,M)

        traj = torch.cat([loc, yaw, vel], dim=-1)  # (bs,R,M,T,6)

        # 5) ===== 扩散后处理（可选）=====
        if self.use_diffusion:
            # 为每个 (bs,R,M) 构造 cond，并把 (bs,R,M,T,6) 打平为 (B*,T,6) 做批量采样
            cond = self._build_cond_embed(enc_emb, r_emb)   # (bs,R,M,Ccond)
            Bstar = bs * R * self.num_mode
            T = self.future_steps

            cond_flat = cond.reshape(Bstar, -1)             # (B*, Ccond)
            traj_flat = traj.reshape(Bstar, T, 6)           # (B*, T, 6)

            # 仅在 refine 模式需要 coarse 轨迹
            if self.diff_refiner.diffusion_mode == "refine":
                x_hat0 = self.diff_refiner.sample(cond_flat, traj_flat, T)   # (B*,T,6)
            else:
                x_hat0 = self.diff_refiner.sample(cond_flat, None, T)        # (B*,T,6)

            traj = x_hat0.reshape(bs, R, self.num_mode, T, 6)

        return traj, pi

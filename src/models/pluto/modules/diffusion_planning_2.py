# add the diffuion model but result in 65.19
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple

# 导入现有特征提取组件
from ..layers.embedding import PointsEncoder
from ..layers.fourier_embedding import FourierEmbedding
from ..layers.mlp_layer import MLPLayer


class TimeStepEmbedding(nn.Module):
    """时间步嵌入：把整数 t 映射到连续向量（sin/cos）"""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.half_dim = dim // 2
        # 频率基（注册为 buffer 以随模型迁移设备）
        emb = torch.exp(
            torch.arange(self.half_dim, dtype=torch.float32)
            * (-torch.log(torch.tensor(10000.0)) / (self.half_dim - 1))
        )
        self.register_buffer("emb", emb, persistent=False)

    def forward(self, t: Tensor) -> Tensor:
        """
        Args:
            t: [bs] 整数时间步
        Returns:
            [bs, dim] 时间步嵌入
        """
        t = t.to(torch.float32).unsqueeze(1)              # [bs, 1]
        freqs = self.emb.unsqueeze(0).to(t.device)        # [1, half_dim]
        ang = t * freqs                                   # [bs, half_dim]
        emb = torch.cat([ang.sin(), ang.cos()], dim=1)    # [bs, dim or dim-1]
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)
        return emb


class ConditionalDenoiseNet(nn.Module):
    """
    条件去噪网络（时间步共享参数）
    - 兼容 cond 形状：
        [bs, R, N, cond_dim]      (首选)
        [bs, R, N, T, cond_dim]   (会对时间维取平均)
        [bs, R, cond_dim]         (会复制到 N)
    - cond_dim 必须和 __init__ 中提供的 cond_dim 一致，否则将报错。
    """
    def __init__(self, dim: int, cond_dim: int, num_heads: int = 2):
        super().__init__()
        self.dim = dim                # denoise 输出 / x 的最后一维 (e.g. traj_dim)
        self.cond_dim = cond_dim      # cond 的最后一维（embedding dim from planner）

        self.time_proj = nn.Linear(dim, dim)    # 把时间嵌入映射到与 x 同维度
        self.cond_proj = nn.Linear(cond_dim, dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, batch_first=True
        )

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: Tensor, cond: Tensor, t_emb: Tensor) -> Tensor:
        """
        Args:
            x:    [bs, R, N, T, dim]     带噪声的轨迹特征（denoiser dim = self.dim）
            cond: 支持多种形状：
                    [bs, R, N, cond_dim]
                    [bs, R, N, T', cond_dim]  (将沿时间维平均)
                    [bs, R, cond_dim]         (复制到 N)
            t_emb: [bs, self.dim]         时间步嵌入（已由 TimeStepEmbedding 产生）
        Returns:
            与 x 同形状的去噪残差/噪声
        """
        # 主形状
        bs, R, N, T, D_x = x.shape
        assert D_x == self.dim, f"x last dim ({D_x}) must equal denoiser dim ({self.dim})"

        # 把 cond 放到与 x 同一 device
        cond = cond.to(x.device)

        # 规范 cond 到 [bs, R, N, cond_dim]
        if cond.dim() == 5:
            # [bs, R, N, T_c, cond_dim] -> 压掉时间维（取均值）
            cond_proc = cond.mean(dim=3)
        elif cond.dim() == 4:
            # [bs, R, N, cond_dim]
            cond_proc = cond
        elif cond.dim() == 3:
            # [bs, R, cond_dim] -> expand 到 N
            cond_proc = cond.unsqueeze(2).expand(bs, R, N, cond.size(-1))
        else:
            raise ValueError(f"Unsupported cond.dim()={cond.dim()}; expected 3/4/5. Cond shape: {tuple(cond.shape)}")

        # 检查 cond 最后一维与初始化的 cond_dim 一致
        if cond_proc.shape[-1] != self.cond_dim:
            raise ValueError(
                f"cond last-dim ({cond_proc.shape[-1]}) != self.cond_dim ({self.cond_dim}). "
                "Please ensure the planner provides cond with the expected embedding dim."
            )

        # 注入时间嵌入（broadcast 到所有 R/N/T）
        t_proj = self.time_proj(t_emb)                       # [bs, dim]
        t_proj = t_proj.view(bs, 1, 1, 1, D_x)               # [bs,1,1,1,dim]
        x = x + t_proj                                      # [bs,R,N,T,dim]

        # Flatten: 时间序列作为 token 序列，按轨迹展开 batch*R*N 个序列
        x_flat = x.view(bs * R * N, T, D_x)                 # [bs*R*N, T, dim]

        # 处理 cond: 将每条轨迹的 cond 投影到 denoiser dim
        cond_flat = cond_proc.view(bs * R * N, self.cond_dim).unsqueeze(1)  # [bs*R*N, 1, cond_dim]
        cond_proj = self.cond_proj(cond_flat)               # [bs*R*N, 1, dim]

        # Cross-Attn: Query = x_flat (T tokens), Key/Value = cond_proj (single token)
        attn_out, _ = self.cross_attn(query=x_flat, key=cond_proj, value=cond_proj)
        x_flat = self.norm1(x_flat + attn_out)

        # FFN (逐 token)
        ffn_out = self.ffn(x_flat)
        x_flat = self.norm2(x_flat + ffn_out)

        # 恢复形状
        x_out = x_flat.view(bs, R, N, T, D_x)
        return x_out



class ConditionalDiffusionGenerator(nn.Module):
    """
    改进版：稳定的 beta/alpha 计算、数值保护、可靠的 _extract、采样阶段不使用 AMP。
    输入 cond: [bs, R, N, cond_dim]，输出 traj: [bs, R, N, T, traj_dim]
    """
    def __init__(
        self,
        cond_dim: int,
        traj_dim: int = 6,
        future_steps: int = 80,
        num_diffusion_steps: int = 30,
        num_samples: int = 20,
    ):
        super().__init__()
        self.traj_dim = traj_dim
        self.future_steps = future_steps
        self.num_diffusion_steps = num_diffusion_steps
        self.num_samples = num_samples

        # 时间嵌入与去噪网络（保持你的实现）
        self.time_embedding = TimeStepEmbedding(traj_dim)
        self.denoise_net = ConditionalDenoiseNet(dim=traj_dim, cond_dim=cond_dim)

        # 小常量防止数值为 0 / sqrt(负数)
        self.eps = 1e-12

        # beta 调度：线性（可替换为余弦），并确保数值稳定
        beta = self._get_beta_schedule()
        # 注册缓冲区
        self.register_buffer("beta", beta)                              # [T]
        alpha = (1.0 - beta).clamp(min=self.eps)                       # [T]
        self.register_buffer("alpha", alpha)
        alpha_cumprod = torch.cumprod(alpha, dim=0).clamp(min=self.eps)  # ᾱ_t
        self.register_buffer("alpha_cumprod", alpha_cumprod)

    def _get_beta_schedule(self) -> Tensor:
        """
        稳定的线性 beta 调度。你可以把这里换成余弦调度，但要保证 beta 在安全区间内。
        """
        beta_start = 1e-4
        beta_end = 2e-2
        return torch.linspace(beta_start, beta_end, self.num_diffusion_steps, dtype=torch.float32)

    def _extract(self, a: Tensor, t: Tensor, x_ref: Tensor) -> Tensor:
        """
        从一维向量 a 中按索引 t 取值，并 reshape 成可以广播到 x_ref 的形状。
        a: [num_steps], t: [bs], x_ref: 用于决定输出维度
        返回: [bs, 1, 1, ..., 1] （与 x_ref.dim() 一致）
        """
        # 确保 a 在 t 的 device 上
        a = a.to(t.device)
        # t 应该为整型索引
        t_idx = t.long()
        out = a[t_idx]   # => [bs]
        return out.view(t.shape[0], *([1] * (x_ref.dim() - 1)))

    def q_sample(self, x0: Tensor, t: Tensor, noise: Optional[Tensor] = None) -> Tensor:
        """
        前向扩散 q(x_t | x_0) = sqrt(alpha_cumprod_t) * x0 + sqrt(1 - alpha_cumprod_t) * noise
        x0: [bs, R, N, T, D], t: [bs]
        """
        if noise is None:
            noise = torch.randn_like(x0)

        # 保护数值
        alpha_cumprod = self.alpha_cumprod.clamp(min=self.eps)
        sqrt_alpha_cumprod = torch.sqrt(alpha_cumprod)
        sqrt_one_minus_alpha_cumprod = torch.sqrt((1.0 - alpha_cumprod).clamp(min=self.eps))

        sqrt_alpha_cumprod_t = self._extract(sqrt_alpha_cumprod, t, x0)
        sqrt_one_minus_alpha_cumprod_t = self._extract(sqrt_one_minus_alpha_cumprod, t, x0)

        return sqrt_alpha_cumprod_t * x0 + sqrt_one_minus_alpha_cumprod_t * noise

    def p_sample(self, x_t: Tensor, t: Tensor, cond: Tensor) -> Tensor:
        """
        单步反向采样（标准 DDPM 公式）
        x_t: [bs, R, N, T, D], t: [bs], cond: [bs, R, N, cond_dim]
        """
        # 取 t 对应的标量（按 batch 展开为 [bs,1,1,1,1] 以便广播）
        betas_t = self._extract(self.beta, t, x_t)
        alpha_t = self._extract(self.alpha, t, x_t)
        alpha_cumprod_t = self._extract(self.alpha_cumprod, t, x_t)

        # alpha_cumprod_{t-1}（把 1 加到开头以避免 t-1 < 0）
        alpha_cumprod_prev = torch.cat(
            [torch.ones_like(self.alpha_cumprod[:1]), self.alpha_cumprod[:-1]], dim=0
        ).to(t.device)
        alpha_cumprod_prev_t = self._extract(alpha_cumprod_prev, t, x_t)

        # 中间量，保护数值
        sqrt_one_minus_alpha_cumprod_t = torch.sqrt((1.0 - alpha_cumprod_t).clamp(min=self.eps))
        sqrt_recip_alpha_t = torch.sqrt((1.0 / alpha_t).clamp(min=self.eps))

        # 预测噪声 eps_pred（注意 denoise_net 输出与 x_t 形状一致）
        t_emb = self.time_embedding(t)                     # [bs, dim]
        eps_pred = self.denoise_net(x_t, cond, t_emb)      # [bs, R, N, T, dim]

        # 后验均值（DDPM 标准公式）
        mean = sqrt_recip_alpha_t * (x_t - betas_t / (sqrt_one_minus_alpha_cumprod_t + 1e-8) * eps_pred)

        # 后验方差（标准 DDPM 公式），并保护非负
        posterior_variance = betas_t * (1.0 - alpha_cumprod_prev_t) / (1.0 - alpha_cumprod_t + 1e-8)
        posterior_variance = posterior_variance.clamp_min(0.0)

        # 若 t == 0 则直接返回 mean（不再加噪声）
        if (t == 0).all():
             return mean
        else:
            noise = torch.randn_like(x_t)
            return mean + torch.sqrt(posterior_variance.clamp_min(self.eps)) * noise

    def forward(self, cond: Tensor) -> Tensor:
        """
        Args:
            cond: [bs, R, N, cond_dim]
        Returns:
            traj: [bs, R, N, T, traj_dim]
        """
        bs, R, N, _ = cond.shape
        device = cond.device

        # 初始噪声 x_T
        x = torch.randn(bs, R, N, self.future_steps, self.traj_dim, device=device)

        # 逆序采样（注意：不要在采样阶段启用 AMP）
        for i in reversed(range(self.num_diffusion_steps)):
            t = torch.full((bs,), i, device=device, dtype=torch.long)
            x = self.p_sample(x, t, cond)

        return x



class DiffusionPlanningDecoder(nn.Module):
    def __init__(
        self,
        num_mode: int = 20,
        decoder_depth: int = 3,
        dim: int = 128,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        future_steps: int = 80,
        yaw_constraint: bool = False,
        cat_x: bool = False,
    ) -> None:
        super().__init__()

        self.num_mode = num_mode
        self.future_steps = future_steps
        self.yaw_constraint = yaw_constraint
        self.cat_x = cat_x
        self.dim = dim

        # 参考线编码
        self.r_pos_emb = FourierEmbedding(3, dim, 64)
        self.r_encoder = PointsEncoder(6, dim)

        # 模式交互（轻量 Transformer）
        self.feature_interact = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=num_heads,
                dim_feedforward=int(dim * mlp_ratio),
                dropout=dropout,
                batch_first=True,
            )
            for _ in range(decoder_depth)
        ])

        self.feature_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )

        # 模式嵌入
        self.m_emb = nn.Parameter(torch.Tensor(1, 1, num_mode, dim))
        nn.init.normal_(self.m_emb, mean=0.0, std=0.01)

        # 条件聚合
        self.cond_aggregator = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, batch_first=True
        )

        if self.cat_x:
            self.cat_x_proj = nn.Linear(2 * dim, dim)

        # 扩散生成器（已经是模式级条件）
        self.diffusion_generator = ConditionalDiffusionGenerator(
            cond_dim=dim, future_steps=future_steps, num_samples=num_mode
        )

        # 评分头
        self.score_head = MLPLayer(dim, dim, 1)

    def forward(self, data, enc_data) -> Tuple[Tensor, Tensor]:
        # 1) 编码器输出
        enc_emb = enc_data["enc_emb"]

        # 2) 参考线特征
        r_position = data["reference_line"]["position"]     # [bs,R,P,2]
        r_vector = data["reference_line"]["vector"]         # [bs,R,P,2]
        r_orientation = data["reference_line"]["orientation"]  # [bs,R,P] or [...,1]
        r_valid_mask = data["reference_line"]["valid_mask"]     # [bs,R,P]
        # r_key_padding_mask: True->padding/invalid, False->valid
        r_key_padding_mask = ~r_valid_mask.any(-1)              # [bs,R]

        # 拼装点特征
        r_feature = torch.cat([
            r_position - r_position[..., 0:1, :2],
            r_vector,
            torch.stack([r_orientation.cos(), r_orientation.sin()], dim=-1),
        ], dim=-1)  # [bs,R,P,6]

        bs, R, P, C = r_feature.shape
        r_valid_mask_flat = r_valid_mask.view(bs * R, P)
        r_feature_flat = r_feature.view(bs * R, P, C)
        r_emb = self.r_encoder(r_feature_flat, r_valid_mask_flat).view(bs, R, -1)  # [bs,R,dim]

        # 位置嵌入
        r_pos = torch.cat([r_position[:, :, 0], r_orientation[:, :, 0, None]], dim=-1)  # [bs,R,3]
        r_emb = r_emb + self.r_pos_emb(r_pos)  # [bs,R,dim]

        # ===========================
        # 关键：使用 r_key_padding_mask 将无效参考线屏蔽（贯通到后续）
        # valid_ref_bool: True 表示有效参考线
        valid_ref_bool = (~r_key_padding_mask)  # [bs,R]  (bool)
        # 把 r_emb 中无效参考线置零，避免后续 cond 聚合 / transformer 引入无意义信息
        r_emb = r_emb * valid_ref_bool.unsqueeze(-1).to(r_emb.dtype)

        # 3) 融合模式嵌入
        m_emb = self.m_emb.repeat(bs, R, 1, 1)                     # [bs,R,num_mode,dim]
        r_emb_expanded = r_emb.unsqueeze(2).repeat(1, 1, self.num_mode, 1)  # [bs,R,num_mode,dim]
        fused_feat = r_emb_expanded + m_emb                        # [bs,R,num_mode,dim]

        # 4) 模式交互（轻量 Transformer）
        fused_feat = fused_feat.view(bs * R, self.num_mode, self.dim)
        for layer in self.feature_interact:
            fused_feat = layer(fused_feat)
        fused_feat = self.feature_proj(fused_feat)                  # [bs*R,num_mode,dim]
        fused_feat = fused_feat.view(bs, R, self.num_mode, self.dim)

        # 再次 mask 掉无效参考线的 fused_feat（以防 transformer 产生非零）
        fused_feat = fused_feat * valid_ref_bool.unsqueeze(-1).unsqueeze(-1).to(fused_feat.dtype)

        # 5) 额外上下文拼接（可选）
        if self.cat_x:
            x = enc_emb[:, 0].unsqueeze(1).unsqueeze(2).repeat(1, R, self.num_mode, 1)
            fused_feat = self.cat_x_proj(torch.cat([fused_feat, x], dim=-1))

        # 6) 条件聚合：把每条参考线上的各 mode 特征聚合成 cond_feat（每条参考线 1 个 token）
        bs, R, M, D = fused_feat.shape
        query = r_emb.unsqueeze(2).view(bs * R, 1, D)    # (bs*R, 1, dim)
        key   = fused_feat.view(bs * R, M, D)            # (bs*R, M, dim)
        value = fused_feat.view(bs * R, M, D)

        cond_feat, _ = self.cond_aggregator(query, key, value)  # (bs*R, 1, dim)
        cond_feat = cond_feat.view(bs, R, D)                    # (bs, R, dim)

        # 与每个 mode 的特征融合 -> 模式级条件
        cond_mode = fused_feat + cond_feat.unsqueeze(2)          # [bs,R,num_mode,dim]

        # 再次确保 cond_mode 中无效参考线为 0（冗余保险）
        cond_mode = cond_mode * valid_ref_bool.unsqueeze(-1).unsqueeze(-1).to(cond_mode.dtype)

        # 7) 扩散生成轨迹（每个 mode 对应一条轨迹）
        traj = self.diffusion_generator(cond_mode)               # [bs,R,num_mode,T,6]

        # 把无效参考线的轨迹置零（或其他默认值），以避免下游使用无效轨迹
        traj = traj * valid_ref_bool.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).to(traj.dtype)

        # 8) 模式评分（基于 fused_feat）
        scores = self.score_head(fused_feat).squeeze(-1)         # [bs,R,num_mode]

        # 用 mask 屏蔽无效参考线的 scores（先给 -1e9，再 softmax，再把无效置 0 并归一化）
        scores = scores.masked_fill(~valid_ref_bool.unsqueeze(-1), float("-1e9"))
        scores = F.softmax(scores, dim=-1)
        scores = scores * valid_ref_bool.unsqueeze(-1).to(scores.dtype)
        scores_sum = scores.sum(dim=-1, keepdim=True) + 1e-12
        scores = scores / scores_sum


        return traj, scores
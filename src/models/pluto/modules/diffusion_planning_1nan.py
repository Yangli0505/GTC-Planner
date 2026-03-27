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
    关键变更（对应问题 #4）：
    - cond 支持形状 [bs, R, N, cond_dim] 的**模式级条件**，而不是 [bs, R, cond_dim]
    - Cross-Attn 的 key/value 只来源于 cond，不再把 cond 重复到 N*T 之前投影（仍然展平为 N*T 与 x 对齐）
    """
    def __init__(self, dim: int, cond_dim: int, num_heads: int = 2):
        super().__init__()
        self.dim = dim
        self.cond_dim = cond_dim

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
            x:    [bs, R, N, T, dim]     带噪声的轨迹特征
            cond: [bs, R, N, cond_dim]   **模式级条件（已融合 fused_feat + cond_feat）**
            t_emb:[bs, dim]              时间嵌入
        Returns:
            与 x 同形状的去噪残差/噪声
        """
        bs, R, N, T, D = x.shape
        assert D == self.dim, "x 的最后一维需要等于 denoise dim"

        # 1) 注入时间嵌入（broadcast 到所有 R/N/T）
        t_emb = self.time_proj(t_emb)                                 # [bs, dim]
        t_emb = t_emb.view(bs, 1, 1, 1, D)                            # [bs,1,1,1,dim]
        x = x + t_emb                                                 # [bs,R,N,T,dim]

        # 2) Cross-Attn 融合条件
        #    - Query: x 展平为 [bs*R, N*T, dim]
        #    - Key/Value: cond 展平并投影为 [bs*R, N*T, dim]（模式维 + 时间维对齐）
        x_flat = x.reshape(bs * R, N * T, D)                          # [bs*R, N*T, dim]
        cond_rep = cond.unsqueeze(3).repeat(1, 1, 1, T, 1)            # [bs,R,N,T,cond_dim]
        cond_flat = cond_rep.reshape(bs * R, N * T, self.cond_dim)    # [bs*R, N*T, cond_dim]
        cond_proj = self.cond_proj(cond_flat)                         # [bs*R, N*T, dim]

        attn_out, _ = self.cross_attn(query=x_flat, key=cond_proj, value=cond_proj)
        x_flat = self.norm1(x_flat + attn_out)

        # 3) FFN（时间维的逐 token 前馈）
        x_ffn_in = x_flat                                             # [bs*R, N*T, dim]
        ffn_out = self.ffn(x_ffn_in)
        x_flat = self.norm2(x_ffn_in + ffn_out)

        # 4) 还原形状
        x = x_flat.view(bs, R, N, T, D)
        return x


class ConditionalDiffusionGenerator(nn.Module):
    """
    条件扩散生成器
    关键变更：
    - (2) 修正了 p_sample 的**后验均值与方差**，使用标准 DDPM 公式
    - (3) 修正了 _extract 的设备问题：现在接收 x_ref（Tensor）而非 shape
    - (4) 支持**模式级条件**：cond 形状 [bs, R, N, cond_dim]
    """
    def __init__(
        self,
        cond_dim: int,
        traj_dim: int = 6,
        future_steps: int = 80,
        num_diffusion_steps: int = 10,
        num_samples: int = 20,
    ):
        super().__init__()
        self.traj_dim = traj_dim
        self.future_steps = future_steps
        self.num_diffusion_steps = num_diffusion_steps
        self.num_samples = num_samples

        self.time_embedding = TimeStepEmbedding(traj_dim)
        self.denoise_net = ConditionalDenoiseNet(dim=traj_dim, cond_dim=cond_dim)

        # β 调度器（注意：这里保持你的原写法；若需要，更推荐线性/余弦调度）
        beta = self._get_beta_schedule()
        self.register_buffer("beta", beta)
        self.register_buffer("alpha", 1.0 - beta)
        self.register_buffer("alpha_cumprod", torch.cumprod(self.alpha, dim=0))

    def _get_beta_schedule(self) -> Tensor:
        """噪声调度（余弦调度，更稳定）"""
        betas = []
        for i in range(self.num_diffusion_steps):
            t = i / self.num_diffusion_steps
            beta = 0.0001 + (0.02 - 0.0001) * (1 - math.cos(math.pi * t)) / 2  # 余弦渐变
            betas.append(beta)
        return torch.tensor(betas, dtype=torch.float32)

    # ---------------------- 工具函数（修复 #3） ----------------------
    def _extract(self, a: Tensor, t: Tensor, x_ref: Tensor) -> Tensor:
        """
        从 1D 向量 a 中按时间步 t 取值，并 reshape 成与 x_ref 广播一致的形状
        - 使用 x_ref 来获取 device 与维度信息，避免从 shape 取 device 的错误
        """
        a = a.to(t.device)                   # 确保与 t 在同设备
        t = t.clamp(0, len(a) - 1)
        out = a[t]                           # [bs]
        return out.view(t.shape[0], *([1] * (x_ref.dim() - 1)))  # [bs, 1, ..., 1]

    # ---------------------- 前向扩散 ----------------------
    def q_sample(self, x0: Tensor, t: Tensor, noise: Optional[Tensor] = None) -> Tensor:
        """
        q(x_t | x_0) = sqrt(ᾱ_t) * x0 + sqrt(1 - ᾱ_t) * ε
        """
        if noise is None:
            noise = torch.randn_like(x0)

        sqrt_alpha_cumprod_t = self._extract(self.alpha_cumprod.sqrt(), t, x0)
        sqrt_one_minus_alpha_cumprod_t = self._extract(torch.sqrt(1.0 - self.alpha_cumprod), t, x0)
        return sqrt_alpha_cumprod_t * x0 + sqrt_one_minus_alpha_cumprod_t * noise

    # ---------------------- 反向采样（修复 #2） ----------------------
    def p_sample(self, x_t: Tensor, t: Tensor, cond: Tensor) -> Tensor:
        """
        标准 DDPM 反向一步：
        μ_t = 1/sqrt(α_t) * (x_t - (β_t / sqrt(1-ᾱ_t)) * ε_θ(x_t, t, cond))
        σ_t^2 = β_t * (1 - ᾱ_{t-1}) / (1 - ᾱ_t)
        t==0 时不加噪声，直接输出均值
        """
        # 标量（按 batch 展开为 [bs,1,1,1,1]）
        betas_t = self._extract(self.beta, t, x_t)
        alpha_t = self._extract(self.alpha, t, x_t)
        alpha_cumprod_t = self._extract(self.alpha_cumprod, t, x_t)

        # ᾱ_{t-1}：拼一个 1 在最前面再索引（避免 t-1 < 0）
        alpha_cumprod_prev = torch.cat(
            [torch.ones_like(self.alpha_cumprod[:1]), self.alpha_cumprod[:-1]], dim=0
        )
        alpha_cumprod_prev = self._extract(alpha_cumprod_prev, t, x_t)

        sqrt_one_minus_alpha_cumprod_t = torch.sqrt(1.0 - alpha_cumprod_t)
        sqrt_recip_alpha_t = torch.sqrt(1.0 / alpha_t)

        # 预测噪声 ε_θ
        t_emb = self.time_embedding(t)                     # [bs, dim]
        eps_pred = self.denoise_net(x_t, cond, t_emb)      # [bs, R, N, T, dim]

        # 后验均值 μ_t
        mean = sqrt_recip_alpha_t * (x_t - betas_t / (sqrt_one_minus_alpha_cumprod_t + 1e-8) * eps_pred)

        # 后验方差 σ_t^2（标准 DDPM）
        posterior_variance = betas_t * (1.0 - alpha_cumprod_prev) / (1.0 - alpha_cumprod_t + 1e-8)
        posterior_variance = posterior_variance.clamp_min(0.0)

        # t==0 不加噪声（注意：此处 t 是 [bs]，采样循环里所有 batch 同步步数，所以用 t[0] 判断）
        if t[0].item() == 0:
            return mean
        else:
            noise = torch.randn_like(x_t)
            return mean + torch.sqrt(posterior_variance.clamp_min(1e-12)) * noise

    def forward(self, cond: Tensor) -> Tensor:
        """
        Args:
            cond: [bs, R, N, cond_dim]  模式级条件（与要生成的 N 条轨迹一一对应）
        Returns:
            生成轨迹: [bs, R, N, T, traj_dim]
        """
        bs, R, N, _ = cond.shape
        device = cond.device

        # 初始化噪声 x_T ~ N(0, I)
        x = torch.randn(bs, R, N, self.future_steps, self.traj_dim, device=device)

        # T, T-1, ..., 0
        for i in reversed(range(self.num_diffusion_steps)):
            t = torch.full((bs,), i, device=device, dtype=torch.long)
            with torch.cuda.amp.autocast(enabled=True):  # 混合精度
                x = self.p_sample(x, t, cond)
            
        return x


class DiffusionPlanningDecoder(nn.Module):
    """
    可直接替换原有 PlanningDecoder 的扩散规划解码器
    关键变更（修复 #4）：
    - 先用 cond_aggregator 得到每条参考线的 cond_feat（[bs,R,dim]），
      再与每个 mode 的 fused_feat 融合为**模式级条件**：
      cond_mode = fused_feat + cond_feat.unsqueeze(2)  -> [bs,R,num_mode,dim]
    - 将 cond_mode 传入扩散模型，确保每个 mode 有自身的条件上下文
    """
    def __init__(
        self,
        num_mode: int = 20,
        decoder_depth: int = 3,
        dim: int = 128,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        future_steps: int = 50,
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

        # 模式交互（简化的交互层，保留轻量注意力能力）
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

        # 条件聚合：把每个参考线上的各 mode 特征聚合成 cond_feat（再与 fused_feat 融合）
        self.cond_aggregator = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, batch_first=True
        )

        # 额外特征拼接（可选）
        if self.cat_x:
            self.cat_x_proj = nn.Linear(2 * dim, dim)

        # 扩散生成器（现在支持模式级条件）
        self.diffusion_generator = ConditionalDiffusionGenerator(
            cond_dim=dim, future_steps=future_steps, num_samples=num_mode
        )

        # 评分头（保持与原 pi_head 对齐；此处仍仅基于 fused_feat，可按需要引入 traj 特征）
        self.score_head = MLPLayer(dim, dim, 1)

    def forward(self, data, enc_data) -> Tuple[Tensor, Tensor]:
        # 1) 编码器输出
        enc_emb = enc_data["enc_emb"]
        # enc_key_padding_mask = enc_data["enc_key_padding_mask"]  # 如需可用

        # 2) 参考线特征
        r_position = data["reference_line"]["position"]     # [bs,R,P,2]
        r_vector = data["reference_line"]["vector"]         # [bs,R,P,2]
        r_orientation = data["reference_line"]["orientation"]  # [bs,R,P] or [...,1]
        r_valid_mask = data["reference_line"]["valid_mask"]     # [bs,R,P]
        r_key_padding_mask = ~r_valid_mask.any(-1)              # [bs,R]

        # 拼装点特征（相对位移 + 切向量 + 角度的 sin/cos）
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

        # 5) 额外上下文拼接（可选）
        if self.cat_x:
            x = enc_emb[:, 0].unsqueeze(1).unsqueeze(2).repeat(1, R, self.num_mode, 1)
            fused_feat = self.cat_x_proj(torch.cat([fused_feat, x], dim=-1))

        # 6) 条件聚合 + 模式级条件融合（修复 #4 的核心）
        #    先把所有 mode 的特征聚合成 cond_feat（每条参考线 1 个 token）
        # query = r_emb.unsqueeze(2)                     # [bs,R,1,dim]
        # key = value = fused_feat                       # [bs,R,num_mode,dim]
        # 1) 先把 4-D 压成 3-D
        bs, R, M, D = fused_feat.shape
        query = r_emb.unsqueeze(2).view(bs * R, 1, D)      # (bs*R, 1, dim)
        key   = fused_feat.view(bs * R, M, D)               # (bs*R, M, dim)
        value = fused_feat.view(bs * R, M, D)

        # 2) 计算 attention
        cond_feat, _ = self.cond_aggregator(query, key, value)  # (bs*R, 1, dim)

        # 3) 还原形状
        cond_feat = cond_feat.view(bs, R, 1, D).squeeze(2)      # (bs, R, dim)
             # [bs,R,dim]

        #    再与每个 mode 的特征融合，形成**模式级条件**
        cond_mode = fused_feat + cond_feat.unsqueeze(2)          # [bs,R,num_mode,dim]

        # 7) 扩散生成 N=num_mode 条轨迹（每条都有自身的 cond）
        traj = self.diffusion_generator(cond_mode)               # [bs,R,num_mode,T,6]

        # 8) 模式评分（与原 pi 对齐；如需更强，可把 traj 编码后拼入 score）
        scores = self.score_head(fused_feat).squeeze(-1)         # [bs,R,num_mode]
        scores = F.softmax(scores, dim=-1).clone()

        return traj, scores

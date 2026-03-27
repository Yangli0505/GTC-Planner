# 显存消耗过高，导致无法训练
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
    """把整数 t 映射到连续向量（sin/cos）。输出维 = model_dim"""
    def __init__(self, model_dim: int):
        super().__init__()
        self.model_dim = model_dim
        half_dim = model_dim // 2
        emb = torch.exp(
            torch.arange(half_dim, dtype=torch.float32) *
            (-torch.log(torch.tensor(10000.0)) / max(half_dim - 1, 1))
        )
        self.register_buffer("emb", emb, persistent=False)

    def forward(self, t: Tensor) -> Tensor:
        """
        Args:
            t: [bs] 整数时间步
        Returns:
            [bs, model_dim]
        """
        t = t.to(torch.float32).unsqueeze(1)     # [bs,1]
        ang = t * self.emb.unsqueeze(0).to(t.device)
        out = torch.cat([ang.sin(), ang.cos()], dim=1)  # [bs, 2*half_dim]
        if out.shape[1] < self.model_dim:
            out = torch.cat([out, out.new_zeros(out.size(0), self.model_dim - out.size(1))], dim=1)
        return out

class ContextCompressor(nn.Module):
    """
    把任意长度 enc_emb: [bs, N_mem, in_dim] 压缩成 K 个上下文 token: [bs, K, model_dim]
    做法：learned queries --(cross-attn)--> context tokens
    """
    def __init__(self, in_dim: int, model_dim: int, num_queries: int = 8, num_heads: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, model_dim)
        self.queries = nn.Parameter(torch.randn(1, num_queries, model_dim) * 0.02)
        self.cross = nn.MultiheadAttention(model_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(model_dim)
        self.ffn = nn.Sequential(
            nn.Linear(model_dim, model_dim * 4), nn.GELU(), nn.Linear(model_dim * 4, model_dim)
        )

    def forward(self, enc_emb: Tensor, enc_mask: Optional[Tensor] = None) -> Tensor:
        """
        enc_emb: [bs, N_mem, in_dim]
        enc_mask: [bs, N_mem] (True=padding) 或 None
        return: [bs, K, model_dim]
        """
        bs, N, _ = enc_emb.shape
        kv = self.in_proj(enc_emb)                 # [bs,N,model_dim]
        q  = self.queries.repeat(bs, 1, 1)         # [bs,K,model_dim]
        ctx, _ = self.cross(q, kv, kv, key_padding_mask=enc_mask)  # [bs,K,model_dim]
        ctx = self.norm(ctx + q)
        ctx = self.norm(ctx + self.ffn(ctx))
        return ctx

class WideConditionalDenoiser(nn.Module):
    """
    内部宽度 model_dim（建议 256/384），输入/输出仍是 traj_dim=6。
    - 时间轴：自注意力（建模时序）
    - 外部条件：把 [bs,K,model_dim] 的上下文 + [bs,R,N,model_dim] 的 cond 拼接成 K+1 个 KV token
    - 对每条轨迹序列做 cross-attn
    """
    def __init__(
        self,
        model_dim: int,
        out_dim: int,
        cond_dim: int,
        num_heads: int = 4,
        depth: int = 4,
        max_T: int = 256,
    ):
        super().__init__()
        self.model_dim = model_dim
        self.out_dim = out_dim
        self.cond_dim = cond_dim

        # 6 <-> model_dim
        self.in_proj  = nn.Linear(out_dim, model_dim)
        self.out_proj = nn.Linear(model_dim, out_dim)

        # 时间步 FiLM 调制
        self.t_proj = nn.Sequential(
            nn.Linear(model_dim, model_dim * 2), nn.SiLU(),
            nn.Linear(model_dim * 2, model_dim * 2)
        )

        # 绝对时间位置编码
        self.time_pe = nn.Parameter(torch.randn(1, max_T, model_dim) * 0.01)

        # 时间自注意力堆叠
        enc_layer = nn.TransformerEncoderLayer(
            d_model=model_dim, nhead=num_heads,
            dim_feedforward=model_dim * 4, activation="gelu",
            batch_first=True
        )
        self.temporal_encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)

        # 条件与上下文投影
        self.cond_proj = nn.Linear(cond_dim, model_dim)
        self.cross = nn.MultiheadAttention(model_dim, num_heads, batch_first=True)
        self.cross_norm = nn.LayerNorm(model_dim)
        self.cross_ffn  = nn.Sequential(
            nn.Linear(model_dim, model_dim * 4), nn.GELU(), nn.Linear(model_dim * 4, model_dim)
        )

    def forward(self, x: Tensor, cond: Tensor, context_tokens: Tensor, t_emb: Tensor) -> Tensor:
        """
        x:      [bs, R, N, T, out_dim]       # 带噪序列
        cond:   [bs, R, N, cond_dim]         # 每条轨迹一个条件 token（已是 model_dim）
        context_tokens: [bs, K, model_dim]   # 压缩后的场景上下文
        t_emb:  [bs, model_dim]              # 时间步嵌入
        """
        bs, R, N, T, _ = x.shape
        H = self.model_dim

        # 1) 输入投影 + 时间位置编码 + 时间步 FiLM
        x = self.in_proj(x)                                   # [bs,R,N,T,H]
        x = x + self.time_pe[:, :T, :].unsqueeze(1).unsqueeze(1)
        gamma, beta = self.t_proj(t_emb).chunk(2, dim=-1)     # [bs,H]→两份
        gamma = gamma.view(bs, 1, 1, 1, H); beta = beta.view(bs, 1, 1, 1, H)
        x = x * (1 + gamma) + beta

        # 2) 时间自注意力（逐轨迹）
        x = x.view(bs * R * N, T, H)
        x = self.temporal_encoder(x)                          # [b*r*n, T, H]

        # 3) 组装 K/V：context K 个 + cond 1 个（共 K+1 个 token）
        cond_tok = self.cond_proj(cond).view(bs * R * N, 1, H)              # [b*r*n,1,H]
        ctx = context_tokens                                                  # [bs,K,H]
        ctx = ctx.unsqueeze(1).unsqueeze(1).expand(bs, R, N, -1, -1)         # [bs,R,N,K,H]
        ctx = ctx.contiguous().view(bs * R * N, -1, H)                        # [b*r*n,K,H]
        kv  = torch.cat([ctx, cond_tok], dim=1)                               # [b*r*n,K+1,H]

        # 4) cross-attn：Query=x 序列（T tokens），K/V=kv（K+1 tokens）
        x2, _ = self.cross(x, kv, kv)                                         # [b*r*n,T,H]
        x = self.cross_norm(x + x2)
        x = self.cross_norm(x + self.cross_ffn(x))

        # 5) 输出投影回 6 维
        x = self.out_proj(x).view(bs, R, N, T, self.out_dim)                  # [bs,R,N,T,6]
        return x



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
    仅围绕两点：更宽 denoiser + 注入 enc_emb 压缩后的 context tokens。
    采样/训练接口与原版保持一致（你可按需再切 v-pred、DDIM、CFG）。
    """
    def __init__(
        self,
        cond_dim: int,                # = model_dim
        traj_dim: int = 6,
        future_steps: int = 80,
        num_diffusion_steps: int = 30,
        model_dim: int = 256,
        num_heads: int = 4,
        depth: int = 4,
        max_T: int = 256,
    ):
        super().__init__()
        self.traj_dim = traj_dim
        self.future_steps = future_steps
        self.num_diffusion_steps = num_diffusion_steps

        # 时间嵌入改用 model_dim
        self.time_embedding = TimeStepEmbedding(model_dim)

        # 更宽的去噪网络
        self.denoise_net = WideConditionalDenoiser(
            model_dim=model_dim, out_dim=traj_dim, cond_dim=cond_dim,
            num_heads=num_heads, depth=depth, max_T=max_T
        )

        # beta/alpha（保留线性；后续可换余弦）
        beta = self._get_beta_schedule()
        self.register_buffer("beta", beta)
        alpha = (1.0 - beta).clamp(min=1e-12)
        self.register_buffer("alpha", alpha)
        alpha_cumprod = torch.cumprod(alpha, dim=0).clamp(min=1e-12)
        self.register_buffer("alpha_cumprod", alpha_cumprod)

    def _get_beta_schedule(self) -> Tensor:
        beta_start = 1e-4
        beta_end = 2e-2
        return torch.linspace(beta_start, beta_end, self.num_diffusion_steps, dtype=torch.float32)

    def _extract(self, a: Tensor, t: Tensor, x_ref: Tensor) -> Tensor:
        a = a.to(t.device); t_idx = t.long()
        return a[t_idx].view(t.shape[0], *([1] * (x_ref.dim() - 1)))

    def q_sample(self, x0: Tensor, t: Tensor, noise: Optional[Tensor] = None) -> Tensor:
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ac = torch.sqrt(self.alpha_cumprod.clamp(min=1e-12))
        sqrt_om = torch.sqrt((1.0 - self.alpha_cumprod).clamp(min=1e-12))
        return self._extract(sqrt_ac, t, x0) * x0 + self._extract(sqrt_om, t, x0) * noise

    def p_sample(self, x_t: Tensor, t: Tensor, cond: Tensor, context_tokens: Tensor) -> Tensor:
        betas_t   = self._extract(self.beta, t, x_t)
        alpha_t   = self._extract(self.alpha, t, x_t)
        ac_t      = self._extract(self.alpha_cumprod, t, x_t)
        ac_prev   = torch.cat([torch.ones_like(self.alpha_cumprod[:1]), self.alpha_cumprod[:-1]], 0).to(t.device)
        ac_prev_t = self._extract(ac_prev, t, x_t)

        sqrt_om_ac_t    = torch.sqrt((1.0 - ac_t).clamp(min=1e-12))
        sqrt_recip_a_t  = torch.sqrt((1.0 / alpha_t).clamp(min=1e-12))

        t_emb   = self.time_embedding(t)                     # [bs, model_dim]
        eps_pred = self.denoise_net(x_t, cond, context_tokens, t_emb)  # [bs,R,N,T,6]

        mean = sqrt_recip_a_t * (x_t - betas_t / (sqrt_om_ac_t + 1e-8) * eps_pred)
        var  = betas_t * (1.0 - ac_prev_t) / (1.0 - ac_t + 1e-8)
        if (t == 0).all():
            return mean
        noise = torch.randn_like(x_t)
        return mean + torch.sqrt(var.clamp_min(1e-12)) * noise

    def forward(self, cond: Tensor, context_tokens: Tensor) -> Tensor:
        """
        cond:            [bs, R, N, cond_dim]    # 这里 cond_dim = model_dim
        context_tokens:  [bs, K, model_dim]
        return: traj     [bs, R, N, T, traj_dim]
        """
        bs, R, N, _ = cond.shape
        device = cond.device
        x = torch.randn(bs, R, N, self.future_steps, self.traj_dim, device=device)
        for i in reversed(range(self.num_diffusion_steps)):
            t = torch.full((bs,), i, device=device, dtype=torch.long)
            x = self.p_sample(x, t, cond, context_tokens)
        return x


class DiffusionPlanningDecoder(nn.Module):
    def __init__(
        self,
        num_mode: int = 6,
        decoder_depth: int = 4,
        dim: int = 128,
        num_heads: int = 8,
        mlp_ratio: float = 4,
        dropout: float = 0.1,
        future_steps: int = 80,
        yaw_constraint: bool = False,
        cat_x: bool = False,
        model_dim: int = 64,           # 扩散去噪内部宽度 256
        num_ctx_tokens: int = 8,        # 压缩后的场景上下文 token 数
        enc_dim: Optional[int] = None,  # enc_emb 的通道数（默认用 dim）
    ) -> None:
        super().__init__()

        self.num_mode = num_mode
        self.future_steps = future_steps
        self.yaw_constraint = yaw_constraint
        self.cat_x = cat_x
        self.dim = dim
        
        self.model_dim = model_dim
        self.enc_dim = enc_dim if enc_dim is not None else dim
        self.num_ctx_tokens = num_ctx_tokens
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
                activation="gelu",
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
            
        self.cond_to_model = nn.Linear(dim, model_dim)
        
        self.ctx_compressor = ContextCompressor(
            in_dim=self.enc_dim, model_dim=model_dim,
            num_queries=num_ctx_tokens, num_heads=num_heads
        )

        # 扩散生成器（已经是模式级条件）
        self.diffusion_generator = ConditionalDiffusionGenerator(
            cond_dim=model_dim, traj_dim=6, future_steps=future_steps)

        # 评分头
        self.score_head = MLPLayer(dim, dim, 1)

    def forward(self, data, enc_data) -> Tuple[Tensor, Tensor]:
        # 1) 编码器输出
        enc_emb = enc_data["enc_emb"]                                 # [bs, N_mem, enc_dim]
        enc_key_padding_mask = enc_data.get("enc_key_padding_mask", None)  # [bs, N_mem] or None

        # 2) 参考线特征
        r_position = data["reference_line"]["position"]       # [bs,R,P,2]
        r_vector = data["reference_line"]["vector"]           # [bs,R,P,2]
        r_orientation = data["reference_line"]["orientation"] # [bs,R,P] 或 [...,1]
        r_valid_mask = data["reference_line"]["valid_mask"]   # [bs,R,P]
        r_key_padding_mask = ~r_valid_mask.any(-1)            # [bs,R], True->padding

        # 点特征（与原版一致）
        r_feature = torch.cat([
            r_position - r_position[..., 0:1, :2],
            r_vector,
            torch.stack([r_orientation.cos(), r_orientation.sin()], dim=-1),
        ], dim=-1)  # [bs,R,P,6]

        bs, R, P, C = r_feature.shape
        r_valid_mask_flat = r_valid_mask.view(bs * R, P)
        r_feature_flat = r_feature.view(bs * R, P, C)
        r_emb = self.r_encoder(r_feature_flat, r_valid_mask_flat).view(bs, R, -1)  # [bs,R,dim]

        # 位置锚点
        r_pos = torch.cat([r_position[:, :, 0], r_orientation[:, :, 0, None]], dim=-1)  # [bs,R,3]
        r_emb = r_emb + self.r_pos_emb(r_pos)                                           # [bs,R,dim]

        # 屏蔽无效参考线
        valid_ref_bool = (~r_key_padding_mask)                                          # [bs,R]
        r_emb = r_emb * valid_ref_bool.unsqueeze(-1).to(r_emb.dtype)

        # 3) 融合模式嵌入 + 模式交互
        m_emb = self.m_emb.repeat(bs, R, 1, 1)                              # [bs,R,M,dim]
        fused_feat = r_emb.unsqueeze(2).repeat(1, 1, self.num_mode, 1) + m_emb  # [bs,R,M,dim]
        fused_feat = fused_feat.view(bs * R, self.num_mode, self.dim)
        for layer in self.feature_interact:
            fused_feat = layer(fused_feat)
        fused_feat = self.feature_proj(fused_feat)                           # [bs*R,M,dim]
        fused_feat = fused_feat.view(bs, R, self.num_mode, self.dim)
        fused_feat = fused_feat * valid_ref_bool.unsqueeze(-1).unsqueeze(-1).to(fused_feat.dtype)

        # 4) 额外上下文拼接（可选）
        if self.cat_x:
            x = enc_emb[:, 0].unsqueeze(1).unsqueeze(2).repeat(1, R, self.num_mode, 1)
            fused_feat = self.cat_x_proj(torch.cat([fused_feat, x], dim=-1))

        # 5) 条件聚合：每条参考线 1 个 cond，再与每个 mode 融合
        bs_, R_, M_, D_ = fused_feat.shape
        query = r_emb.unsqueeze(2).view(bs_ * R_, 1, D_)           # (bs*R,1,dim)
        key   = fused_feat.view(bs_ * R_, M_, D_)                  # (bs*R,M,dim)
        value = key
        cond_feat, _ = self.cond_aggregator(query, key, value)     # (bs*R,1,dim)
        cond_feat = cond_feat.view(bs_, R_, D_)                    # (bs,R,dim)
        cond_mode = fused_feat + cond_feat.unsqueeze(2)            # [bs,R,M,dim]
        cond_mode = cond_mode * valid_ref_bool.unsqueeze(-1).unsqueeze(-1).to(cond_mode.dtype)

        # 6) 【关键①】cond 投到 denoiser 的 model_dim
        cond_mode_md = self.cond_to_model(cond_mode)               # [bs,R,M,model_dim]

        # 7) 【关键②】enc_emb 压缩为 K 个上下文 token
        # enc_emb 的通道如果和 enc_dim 不同，ContextCompressor 的 in_proj 也能适配
        context_tokens = self.ctx_compressor(enc_emb, enc_key_padding_mask)  # [bs,K,model_dim]

        # 8) 扩散生成轨迹（每个 mode 一条）
        traj = self.diffusion_generator(cond_mode_md, context_tokens)        # [bs,R,M,T,6]
        traj = traj * valid_ref_bool.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).to(traj.dtype)

        # 9) 模式评分（暂保留原实现；后续可改为基于 traj 的能量/判别器/或 RL）
        scores = self.score_head(fused_feat).squeeze(-1)           # [bs,R,M]
        scores = scores.masked_fill(~valid_ref_bool.unsqueeze(-1), float("-1e9"))
        scores = F.softmax(scores, dim=-1)
        scores = scores * valid_ref_bool.unsqueeze(-1).to(scores.dtype)
        scores = scores / (scores.sum(dim=-1, keepdim=True) + 1e-12)

        return traj, scores
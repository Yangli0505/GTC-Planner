# ====== Diffusion-Style Trajectory Decoder (No extra inputs, No internal loss) ======
# 说明：
# 1) 不改变你的输入/输出接口；不在内部引入任何新的 data 字段；
# 2) 不在内部计算 loss，外部依然用你原有的 loss 监督 traj；
# 3) 把“轨迹头”替换为：在低维 Bézier 控制点 z 上进行若干步（可微）DDIM 迭代 -> 解码出整条轨迹；
# 4) 训练默认 deterministic（eta=0，且 z_T=MLP(q)），保证稳定收敛；推理可选随机初始化以提升多样性。

from typing import Optional, Dict, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..layers.embedding import PointsEncoder
from ..layers.fourier_embedding import FourierEmbedding
from ..layers.mlp_layer import MLPLayer


# -----------------------------
# 几何与 Bézier 解码工具
# -----------------------------
def _bernstein(n: int, k: int, t: Tensor) -> Tensor:
    """Bernstein 基函数：C(n,k) t^k (1-t)^(n-k)，t:(...,T,1)"""
    from math import comb
    return comb(n, k) * (t ** k) * ((1 - t) ** (n - k))

def bezier_decode(ctrl: Tensor, t_grid: Tensor) -> Tensor:
    """
    Bézier 解码：ctrl:(B,R,M,K,2) -> xy:(B,R,M,T,2)
    说明：控制点在“参考线起点切向对齐”的局部坐标系里表示
    """
    B, R, M, K, _ = ctrl.shape
    T = t_grid.numel()
    t = t_grid.view(1,1,1,T,1).to(ctrl.device)  # (1,1,1,T,1)
    n = K - 1
    out = 0.0
    for k in range(K):
        Bnk = _bernstein(n, k, t)                         # (1,1,1,T,1)
        out = out + Bnk * ctrl.unsqueeze(3)[:,:,:,:,k,:]  # 广播相加
    return out  # (B,R,M,T,2)

def bezier_first_derivative(ctrl: Tensor, t_grid: Tensor) -> Tensor:
    """
    Bézier 一阶导数（用于速度/朝向）: (K-1)*Bézier(diff_ctrl, t)
    返回在“局部坐标系”下的速度：(B,R,M,T,2)
    """
    B,R,M,K,_ = ctrl.shape
    if K < 2:
        return torch.zeros(B,R,M,t_grid.numel(),2, device=ctrl.device, dtype=ctrl.dtype)
    diff = (K-1) * (ctrl[...,1:,:] - ctrl[...,:-1,:])     # (B,R,M,K-1,2)
    T = t_grid.numel()
    t = t_grid.view(1,1,1,T,1).to(ctrl.device)
    n = (K-1) - 1
    out = 0.0
    for k in range(K-1):
        Bnk = _bernstein(n, k, t) if K-1>1 else torch.ones_like(t)
        out = out + Bnk * diff.unsqueeze(3)[:,:,:,:,k,:]
    return out  # (B,R,M,T,2)

def rotate2d_batch(xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """
    把局部 xy 旋转 yaw（正角为逆时针）。xy 可以是 (..., 2) 或 (..., T, 2)。
    yaw 可以少若干尾维（比如 (B,R,1,1)），函数内部自动向右扩到与 xy 的倒数第2维对齐。
    返回与 xy 同形状。
    """
    c = torch.cos(yaw)
    s = torch.sin(yaw)

    # 把 c, s 的维度补到与 xy 在倒数第二维对齐（即 x/y 分量之前）
    while c.dim() < xy.dim() - 1:
        c = c.unsqueeze(-1)
        s = s.unsqueeze(-1)

    x = xy[..., 0]
    y = xy[..., 1]
    xr = c * x - s * y
    yr = s * x + c * y
    return torch.stack([xr, yr], dim=-1)


# -----------------------------
# 轻量 DDIM 调度（cosine ᾱ_t）
# -----------------------------
class CosineSchedule:
    def __init__(self, n_steps: int):
        self.n_steps = n_steps
        t = torch.linspace(0, n_steps, n_steps+1)
        s = 0.008
        f = torch.cos(((t/n_steps + s) / (1+s)) * math.pi * 0.5)
        self.alpha_bar = (f/f[0])**2  # (n_steps+1,)

    def to(self, device):
        self.alpha_bar = self.alpha_bar.to(device)
        return self

    def ab(self, t_idx: Tensor) -> Tensor:
        return self.alpha_bar[t_idx]

# -----------------------------
# 条件“去噪”网络（v-pred 风格），作为解码头
# -----------------------------
class DiffusionHead(nn.Module):
    """
    输入：q(条件)、当前控制点 z_t、时间步索引 t_idx
    输出：v 估计（v-pred 形式，稳定）
    注意：我们不在内部做 loss，这个头仅服务于“展开的迭代解码”。
    """
    def __init__(self, dim_q: int, z_dim: int, t_emb_dim: int=64):
        super().__init__()
        self.t_emb = FourierEmbedding(1, t_emb_dim, 32)
        self.net = nn.Sequential(
            nn.Linear(dim_q + z_dim + t_emb_dim, 4*dim_q), nn.GELU(),
            nn.Linear(4*dim_q, 2*dim_q), nn.GELU(),
            nn.Linear(2*dim_q, z_dim),
        )

    def forward(self, q: Tensor, z_t: Tensor, t_idx: Tensor) -> Tensor:
        te = self.t_emb(t_idx.unsqueeze(-1).float())  # (B,R,M,t_emb)
        x  = torch.cat([q, z_t, te], dim=-1)
        return self.net(x)  # v 估计

# -----------------------------
# （保持不变）单层 Decoder：R2R -> M2M -> Cross
# -----------------------------
class DecoderLayer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, dropout) -> None:
        super().__init__()
        self.dim = dim
        self.r2r_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.m2m_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim),
        )
        self.norm1 = nn.LayerNorm(dim); self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim); self.norm4 = nn.LayerNorm(dim)
        self.dropout_r2r = nn.Dropout(dropout)
        self.dropout_m2m = nn.Dropout(dropout)
        self.dropout_cross = nn.Dropout(dropout)

    def forward(self,
                tgt: Tensor,               # (B,R,M,D)
                memory: Tensor,            # (B,N,D)
                tgt_key_padding_mask: Optional[Tensor] = None,    # (B,R)
                memory_key_padding_mask: Optional[Tensor] = None, # (B,N)
                m_pos: Optional[Tensor] = None) -> Tensor:        # (1,M,D)
        B,R,M,D = tgt.shape

        # --- R2R: 同模态内跨参考线交互 ---
        x = tgt.transpose(1,2).reshape(B*M, R, D)             # (B*M, R, D)
        y = self.norm1(x)
        y = self.r2r_attn(y, y, y, key_padding_mask=tgt_key_padding_mask.repeat(M,1))[0]
        x = x + self.dropout_r2r(y)

        # --- M2M: 同参考线内跨模态交互 ---
        tmp = x.reshape(B,M,R,D).transpose(1,2).reshape(B*R, M, D)  # (B*R, M, D)
        valid_mask = ~tgt_key_padding_mask.reshape(-1)              # (B*R,)
        valid = tmp[valid_mask]                                     # (<N>, M, D)
        y = self.norm2(valid)
        if m_pos is not None:
            y = y + m_pos.expand(1, *y.shape[1:])                             # (1,M,D)
        y,_ = self.m2m_attn(y, y, y)
        valid = valid + self.dropout_m2m(y)
        tmp = torch.zeros_like(tmp)
        tmp[valid_mask] = valid

        # --- Cross: 与编码器 memory 融合 ---
        x = tmp.reshape(B,R,M,D).view(B, R*M, D)                    # (B, R*M, D)
        y = self.norm3(x)
        y = self.cross_attn(y, memory, memory, key_padding_mask=memory_key_padding_mask)[0]
        x = x + self.dropout_cross(y)
        y = self.norm4(x); y = self.ffn(y)
        out = (x + y).reshape(B,R,M,D)
        return out


# -----------------------------
# 主类：PlanningDecoder（接口与原版一致）
# -----------------------------
class PlanningDecoder(nn.Module):
    """
    与原版相同接口：0
      forward(data, enc_data) -> traj:(B,R,M,T,6), pi:(B,R,M)

    关键差异：
      - 轨迹头由 MLP 改为“扩散式控制点解码”（可微 DDIM 展开），内部不计算任何 loss；
      - 训练时 deterministic（z_T=MLP(q) + DDIM eta=0），外部仍用你的原始损失对 traj 监督；
      - 推理时可选 stochastic（z_T ~ N(0,I)），以获得多样候选（不需要额外输入）。
    """
    def __init__(self,
                 num_mode: int,
                 decoder_depth: int,
                 dim: int,
                 num_heads: int,
                 mlp_ratio: int,
                 dropout: float,
                 future_steps: int,
                 yaw_constraint: bool=False,
                 cat_x: bool=False,
                 # 以下参数仅影响内部迭代，不改变接口
                 K_ctrl: int = 6,              # Bézier 控制点数（建议 6~8）
                 diffusion_steps: int = 50,    # “虚拟”扩散总步数（仅用于索引 ᾱ_t）
                 ddim_steps: int = 10,         # 展开迭代步数（训练/推理均使用）
                 dt: float = 0.1,              # 速度换算的时间分辨
                 stochastic_infer: bool = False):  # 推理是否用随机初始 z_T
        super().__init__()
        self.num_mode = num_mode
        self.future_steps = future_steps
        self.yaw_constraint = yaw_constraint
        self.cat_x = cat_x

        # --- 主干与原版一致 ---
        self.decoder_blocks = nn.ModuleList([
            DecoderLayer(dim, num_heads, mlp_ratio, dropout) for _ in range(decoder_depth)
        ])
        self.r_pos_emb = FourierEmbedding(3, dim, 64)
        self.r_encoder = PointsEncoder(6, dim)
        self.q_proj = nn.Linear(2*dim, dim)

        self.m_emb = nn.Parameter(torch.Tensor(1,1,num_mode,dim))
        self.m_pos = nn.Parameter(torch.Tensor(1,num_mode,dim))
        nn.init.normal_(self.m_emb, mean=0.0, std=0.01)
        nn.init.normal_(self.m_pos, mean=0.0, std=0.01)

        if self.cat_x:
            self.cat_x_proj = nn.Linear(2*dim, dim)

        # --- 扩散头：在低维控制点 z 上进行去噪迭代 ---
        self.K = K_ctrl
        self.Z = 2 * K_ctrl                          # 每个控制点 (x,y)
        self.diff_head = DiffusionHead(dim, self.Z)
        self.schedule = CosineSchedule(diffusion_steps)
        self.ddim_steps = ddim_steps
        self.dt = dt
        self.stochastic_infer = stochastic_infer

        # --- z_T 的初始化器（训练时用确定性起点保证稳定、可微）---
        self.init_head = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(),
            nn.Linear(dim, self.Z)                  # z_T_init = MLP(q)
        )

        # --- pi 头保持一致（可继续参与你原有 loss） ---
        self.pi_head = MLPLayer(dim, dim, 1)

        # --- 时间网格（0..1），供 Bézier 解码 ---
        self.register_buffer("t_grid", torch.linspace(0., 1., steps=future_steps), persistent=False)

    # ====== 内部：构建查询与局部坐标 ======
    def _build_queries(self, data: Dict, enc_data: Dict):
        enc_emb = enc_data["enc_emb"]                       # (B,N,D)
        enc_kpm = enc_data["enc_key_padding_mask"]          # (B,N)

        r_position = data["reference_line"]["position"]     # (B,R,P,2)
        r_vector   = data["reference_line"]["vector"]       # (B,R,P,2)
        r_orient   = data["reference_line"]["orientation"]  # (B,R,P)
        r_valid    = data["reference_line"]["valid_mask"]   # (B,R,P)
        r_kpm = ~r_valid.any(-1)                            # (B,R)

        # 参考线几何特征（相对第一点 + 切向 + cos/sin(yaw)）
        r_feat = torch.cat([
            r_position - r_position[...,0:1,:],
            r_vector,
            torch.stack([r_orient.cos(), r_orient.sin()], dim=-1),
        ], dim=-1)                                         # (B,R,P,6)

        B,R,P,_ = r_feat.shape
        feat = r_feat.reshape(B*R, P, -1)
        valid = r_valid.view(B*R, P)
        r_emb = self.r_encoder(feat, valid).view(B,R,-1)    # (B,R,D)

        r_pos = torch.cat([r_position[:,:,0], r_orient[:,:,0,None]], dim=-1)  # (B,R,3)
        r_emb = r_emb + self.r_pos_emb(r_pos)               # (B,R,D)

        r_emb = r_emb.unsqueeze(2).repeat(1,1,self.num_mode,1)  # (B,R,M,D)
        m_emb = self.m_emb.repeat(B, R, 1, 1)                   # (B,R,M,D)
        q = self.q_proj(torch.cat([r_emb, m_emb], dim=-1))      # (B,R,M,D)

        # 局部坐标参考（平移 + 旋转角，仅取参考线起点）
        x0 = r_position[:,:,0,:]                 # (B,R,2)
        yaw0 = r_orient[:,:,0]                   # (B,R)
        return q, enc_emb, enc_kpm, r_kpm, x0, yaw0

    # ====== 内部：DDIM 展开（训练/推理共用，不依赖外部 loss）======
    def _ddim_unroll(self, q: Tensor) -> Tensor:
        """
        在低维控制点空间展开 ddim_steps 次：
          训练期（通常 self.training=True）：用“确定性起点” z_T = init_head(q)，确保稳定可微；
          推理期：
            - 若 self.stochastic_infer=False：与训练同样确定性，结果可复现；
            - 若 True：用 z_T ~ N(0,I) 做随机起点，得到多样候选（不改变接口）。
        返回：ctrl (B,R,M,K,2) —— 局部坐标系下的控制点
        """
        B,R,M,D = q.shape
        device = q.device
        sched = self.schedule.to(device)

        # ---- 选择 z_T 起点 ----
        if self.training or (not self.stochastic_infer):
            # 确定性：便于端到端训练稳定
            z = self.init_head(q)                             # (B,R,M,Z)
        else:
            # 随机性：推理可获得多样候选
            z = torch.randn(B,R,M,self.Z, device=device)

        # ---- 均匀采样若干 t 索引，用作“虚拟”时间步（不需外部输入）----
        # 注：这里只用它来构建 ᾱ_t 与 ᾱ_{t-Δ}，eta=0（确定性 DDIM）
        ts = torch.linspace(sched.n_steps, 1, steps=self.ddim_steps, device=device).long()

        # ---- 迭代去噪（可微）：每步 z -> v -> x0 -> z_prev ----
        for i, t_idx in enumerate(ts):
            t_tensor = t_idx.expand(B,R,M)                    # (B,R,M)
            a_bar_t = sched.ab(t_tensor).unsqueeze(-1)        # (B,R,M,1)

            # v 估计（条件仅用 q，不引入新输入）
            v = self.diff_head(q, z, t_tensor)                # (B,R,M,Z)

            # v-pred 对应的 x0 估计：x0 = sqrt(ᾱ_t) z - sqrt(1-ᾱ_t) v
            x0 = a_bar_t.sqrt() * z - (1 - a_bar_t).sqrt() * v

            # 上一个时间步索引（均匀步长），到 0 截断
            t_prev = max(int(t_idx.item()) - int(sched.n_steps//self.ddim_steps), 0)
            a_bar_prev = sched.ab(torch.full_like(t_tensor, t_prev)).unsqueeze(-1)

            # 确定性 DDIM 更新（eta=0）：z_{t-1} = sqrt(ᾱ_{t-1}) x0 + sqrt(1-ᾱ_{t-1}) v
            z = a_bar_prev.sqrt() * x0 + (1 - a_bar_prev).sqrt() * v

        ctrl = z.reshape(B,R,M,self.K,2)                      # (B,R,M,K,2)
        return ctrl

    # ====== 前向：接口与原版完全一致 ======
    def forward(self, data: Dict, enc_data: Dict) -> Tuple[Tensor, Tensor]:
        """
        返回：
          traj: (B,R,M,T,6)  -> [x,y | cos(yaw),sin(yaw) | vx,vy]
          pi:   (B,R,M)
        注意：
          - 不读取任何新的 data 字段；
          - 不在内部计算 loss（外部沿用你的原损失）。
        """
        # 1) 构建 q 与几何参考（与原版一致）
        q, enc_emb, enc_kpm, r_kpm, x0, yaw0 = self._build_queries(data, enc_data)

        # 2) 经过多层 Decoder（与原版一致）
        for blk in self.decoder_blocks:
            q = blk(q, enc_emb, tgt_key_padding_mask=r_kpm,
                    memory_key_padding_mask=enc_kpm, m_pos=self.m_pos)
            assert torch.isfinite(q).all(), "Decoder block produced NaN/Inf."

        # 可选：拼接自车槽位（保持与原版兼容）
        if self.cat_x:
            x = enc_emb[:,0].unsqueeze(1).unsqueeze(2).repeat(1, q.size(1), q.size(2), 1)
            q = self.q_proj(torch.cat([q, x], dim=-1))

        # 3) 低维控制点空间进行 DDIM 展开（无外部输入、可微）
        ctrl_local = self._ddim_unroll(q)                     # (B,R,M,K,2) 局部坐标

        # 4) Bézier 解码 -> 局部轨迹
        xy_local = bezier_decode(ctrl_local, self.t_grid)     # (B,R,M,T,2)
        dxy_local_dt = bezier_first_derivative(ctrl_local, self.t_grid)  # (B,R,M,T,2)

        # 5) 映射回世界坐标（以参考线起点 SE(2) 框架）
        yaw0_expand = yaw0.unsqueeze(2).unsqueeze(3)          # (B,R,1,1)
        xy_world = rotate2d_batch(xy_local, yaw0_expand) + x0.unsqueeze(2).unsqueeze(3)  # (B,R,M,T,2)
        v_local = dxy_local_dt / max(self.dt, 1e-3)           # (B,R,M,T,2)
        v_world = rotate2d_batch(v_local, yaw0_expand)        # (B,R,M,T,2)

        # 6) 朝向由速度方向估计（光滑、可微）
        eps = 1e-6
        yaw = torch.atan2(v_world[...,1], v_world[...,0] + eps)     # (B,R,M,T)
        yaw_vec = torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1)  # (B,R,M,T,2)

        # 7) 组装输出轨迹（与原版形状一致）
        traj = torch.cat([xy_world, yaw_vec, v_world], dim=-1)      # (B,R,M,T,6)

        # 8) pi 头保持（外部可继续用原损失或蒸馏 LQR 分数）
        pi = self.pi_head(q).squeeze(-1)                            # (B,R,M)

        return traj, pi

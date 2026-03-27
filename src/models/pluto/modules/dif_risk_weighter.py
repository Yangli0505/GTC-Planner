# src/modules/dif_risk_weighter.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class _DirectionalHead(nn.Module):
    """
    小型 MLP，用于预测 [w_long, w_lat] 这两个方向性约束权重的logits。
    输入: token embedding [B, N, D]
    输出: logits [B, N, 2]
    """
    def __init__(self, dim: int, hidden_dim: int = None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = max(64, dim // 2)

        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D]
        return self.net(x)  # [B, N, 2]


class _DirectionalProjector(nn.Module):
    """
    输入 token embedding x，输出两个方向子特征:
    - long_feat (纵向相关特征)
    - lat_feat  (横向相关特征)
    这两个特征随后会被各自权重放大再加回原embedding。
    """
    def __init__(self, dim: int):
        super().__init__()
        self.long_proj = nn.Linear(dim, dim)
        self.lat_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor):
        long_feat = self.long_proj(x)  # [B, N, D]
        lat_feat = self.lat_proj(x)    # [B, N, D]
        return long_feat, lat_feat


class DirectionalInteractionWeighter(nn.Module):
    """
    DIF-RATW 主模块。
    对 agent / map / static 三类 token:
      1. 预测两个方向性约束权重: w_long, w_lat
      2. 用这些权重强调对应的方向特征分量
         x_enh = x + alpha_long * w_long * long_feat
                    + alpha_lat  * w_lat  * lat_feat

    注意：
    - 不改变 token 数量和顺序
    - 不改变通道维度 D
    - 直接可接入你现有 PlanningModel
    """

    def __init__(
        self,
        dim: int,
        alpha_long: float = 1.0,
        alpha_lat: float = 1.0,
        hidden_dim: int = None,
    ):
        super().__init__()

        # 三类stream各自一套 head + projector
        self.agent_head = _DirectionalHead(dim, hidden_dim)
        self.map_head = _DirectionalHead(dim, hidden_dim)
        self.static_head = _DirectionalHead(dim, hidden_dim)

        self.agent_proj = _DirectionalProjector(dim)
        self.map_proj = _DirectionalProjector(dim)
        self.static_proj = _DirectionalProjector(dim)

        # 缩放系数: 控制注入强度
        self.alpha_long = alpha_long
        self.alpha_lat = alpha_lat

    def _enhance_stream(
        self,
        x: torch.Tensor,
        head: nn.Module,
        projector: nn.Module,
    ):
        """
        对单一stream进行增强:
        - x: [B, N, D]
        返回:
        - x_enh: [B, N, D]
        - w_long: [B, N, 1]
        - w_lat:  [B, N, 1]
        """
        # 1) 预测方向性约束权重 (logits -> sigmoid -> in (0,1))
        logits = head(x)             # [B, N, 2]
        weights = torch.sigmoid(logits)  # [B, N, 2]
        w_long = weights[..., 0:1]   # [B, N, 1]
        w_lat = weights[..., 1:1+1]  # [B, N, 1]

        # 2) 方向子特征
        long_feat, lat_feat = projector(x)   # each: [B, N, D]

        # 3) 注入方向性信息
        x_enh = x \
            + self.alpha_long * w_long * long_feat \
            + self.alpha_lat  * w_lat  * lat_feat

        return x_enh, w_long, w_lat

    def forward(
        self,
        x_agent: torch.Tensor,    # [B, A, D]
        x_map: torch.Tensor,      # [B, P, D]
        x_static: torch.Tensor,   # [B, S, D]
    ):
        # agent tokens
        x_agent_enh, wL_agent, wT_agent = self._enhance_stream(
            x_agent,
            self.agent_head,
            self.agent_proj,
        )

        # map tokens
        x_map_enh, wL_map, wT_map = self._enhance_stream(
            x_map,
            self.map_head,
            self.map_proj,
        )

        # static tokens
        x_static_enh, wL_static, wT_static = self._enhance_stream(
            x_static,
            self.static_head,
            self.static_proj,
        )

        aux = {
            "w_long": {
                "agent": wL_agent,    # [B, A, 1]  纵向约束强度
                "map": wL_map,        # [B, P, 1]
                "static": wL_static,  # [B, S, 1]
            },
            "w_lat": {
                "agent": wT_agent,    # [B, A, 1]  横向约束强度
                "map": wT_map,        # [B, P, 1]
                "static": wT_static,  # [B, S, 1]
            },
        }

        return x_agent_enh, x_map_enh, x_static_enh, aux

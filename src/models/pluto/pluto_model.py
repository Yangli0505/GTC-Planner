# file: models/planning_model_zirg.py
from copy import deepcopy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.training.modeling.torch_module_wrapper import TorchModuleWrapper
from nuplan.planning.training.preprocessing.target_builders.ego_trajectory_target_builder import EgoTrajectoryTargetBuilder
from src.feature_builders.pluto_feature_builder import PlutoFeatureBuilder

from .layers.fourier_embedding import FourierEmbedding
from .layers.transformer import TransformerEncoderLayer
from .modules.agent_encoder import AgentEncoder
from .modules.agent_predictor import AgentPredictor
from .modules.map_encoder import MapEncoder
from .modules.static_objects_encoder import StaticObjectsEncoder
from .modules.planning_decoder_wan5 import PlanningDecoder
from .layers.mlp_layer import MLPLayer

trajectory_sampling = TrajectorySampling(num_poses=8, time_horizon=8, interval_length=1)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0:
            random_tensor.div_(keep_prob)
        return x * random_tensor


class ZIRGBlock(nn.Module):  # Zero-Initialized Residual Graph Block
    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1,
                 drop_path: float = 0.0, top_k_inference: int = 64):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.top_k_inference = top_k_inference

        # Pre-LN Transformer 结构
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.qkv_proj = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

        self.attn_dropout = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x, pos_xy, key_padding_mask=None, dist=None, training=True, global_step=None, dist_bias_alpha_veh=None, dist_bias_alpha_ped=None, agent_types = None, data = None):
        B, N, D = x.shape
        residual = x
        x_norm = self.norm1(x)
        qkv = self.qkv_proj(x_norm).reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        if dist is not None:
            if agent_types is not None and dist.shape[1] == dist.shape[2]:
                A = agent_types.shape[1]
                is_ped = ((agent_types == 4) | (agent_types == 5)).float()  # (B,A)
                is_veh = (1 - is_ped)

                alpha_veh = 1.8 + torch.tanh(dist_bias_alpha_veh) * 1.2
                alpha_ped = -torch.tanh(dist_bias_alpha_ped) * 5.2

                bias = torch.zeros_like(dist)

                bias[:, :A, :] -= dist[:, :A, :] * alpha_veh * is_veh.unsqueeze(-1)
                bias[:, :A, :] -= dist[:, :A, :] * alpha_ped * is_ped.unsqueeze(-1)

                attn = attn + bias.unsqueeze(1)
            else:
                alpha_map = 1.5
                attn = attn - dist.unsqueeze(1) * alpha_map

        if not training and self.top_k_inference < N:
            if dist is None:
                dist = torch.cdist(pos_xy, pos_xy)
            _, idx = torch.topk(dist, k=self.top_k_inference, dim=-1, largest=False)
            mask = torch.zeros(B, N, N, device=x.device, dtype=torch.bool)
            mask.scatter_(2, idx, True)
            attn = attn.masked_fill(~mask.unsqueeze(1), -1e9)

        if key_padding_mask is not None:
            attn = attn.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), -1e9)

        attn = attn.softmax(dim=-1)
        attn = self.attn_dropout(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        out = self.out_proj(out)
        x = residual + self.drop_path(out)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

class PlanningModel(TorchModuleWrapper):
    def __init__(
        self,
        dim=128,
        state_channel=6,
        polygon_channel=6,
        history_channel=9,
        history_steps=21,
        future_steps=80,
        encoder_depth=4,
        decoder_depth=4,
        gnn_layers=4,
        drop_path=0.2,
        dropout=0.1,
        num_heads=8,
        num_modes=6,
        use_ego_history=False,
        state_attn_encoder=True,
        state_dropout=0.75,
        use_hidden_proj=False,
        cat_x=False,
        ref_free_traj=False,
        feature_builder: PlutoFeatureBuilder = PlutoFeatureBuilder(),
    ):
        super().__init__(
            feature_builders=[feature_builder],
            target_builders=[EgoTrajectoryTargetBuilder(trajectory_sampling)],
            future_trajectory_sampling=trajectory_sampling,
        )

        self.dim = dim
        self.history_steps = history_steps
        self.future_steps = future_steps
        self.use_hidden_proj = use_hidden_proj
        self.num_modes = num_modes
        self.radius = feature_builder.radius
        self.ref_free_traj = ref_free_traj

        self.pos_emb = FourierEmbedding(3, dim, 64)

        self.agent_encoder = AgentEncoder(
            state_channel=state_channel, history_channel=history_channel, dim=dim,
            hist_steps=history_steps, drop_path=drop_path,
            use_ego_history=use_ego_history, state_attn_encoder=state_attn_encoder,
            state_dropout=state_dropout,
        )
        self.map_encoder = MapEncoder(dim=dim, polygon_channel=polygon_channel, use_lane_boundary=True)
        self.static_objects_encoder = StaticObjectsEncoder(dim=dim)

        dpr = torch.linspace(0, drop_path, encoder_depth).tolist()
        self.transformer_blocks = nn.ModuleList([
            TransformerEncoderLayer(dim=dim, num_heads=num_heads, drop_path=dpr[i])
            for i in range(encoder_depth)
        ])

        self.use_gnn = True
        gnn_dpr = torch.linspace(0, drop_path, gnn_layers).tolist()
        self.gnn_blocks = nn.ModuleList([
            ZIRGBlock(dim=dim, num_heads=num_heads, dropout=dropout,
                      drop_path=gnn_dpr[i], top_k_inference=64)
            for i in range(gnn_layers)
        ])

        self.gnn_gate = nn.Parameter(torch.tensor(0.0))
        self.dist_bias_alpha_veh = nn.Parameter(torch.tensor(1.5))  # ← 恢复78.64版本
        self.dist_bias_alpha_ped = nn.Parameter(torch.tensor(-4.0))
        self.agent_type_emb = nn.Embedding(10, self.dim)

        self.norm = nn.LayerNorm(dim)

        self.agent_predictor = AgentPredictor(dim=dim, future_steps=future_steps)
        self.planning_decoder = PlanningDecoder(
            num_mode=num_modes, decoder_depth=decoder_depth, dim=dim,
            num_heads=num_heads, mlp_ratio=4, dropout=dropout,
            cat_x=cat_x, future_steps=future_steps,
        )

        if use_hidden_proj:
            self.hidden_proj = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        if ref_free_traj:
            self.ref_free_decoder = MLPLayer(dim, 2 * dim, future_steps * 4)

        self.apply(self._init_weights)
        self._zero_init_gnn_branch()

        self.global_step = 0

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def _zero_init_gnn_branch(self):
        print("Zero-initializing all output projections in ZIRG branch (including MLP)")
        for blk in self.gnn_blocks:
            nn.init.constant_(blk.out_proj.weight, 0.0)
            nn.init.constant_(blk.out_proj.bias, 0.0)
            nn.init.constant_(blk.mlp[-2].weight, 0.0)
            nn.init.constant_(blk.mlp[-2].bias, 0.0)

    def forward(self, data):
        self.global_step = getattr(self, "global_step", 0) + 1

        agent_pos = data["agent"]["position"][:, :, self.history_steps - 1]
        agent_heading = data["agent"]["heading"][:, :, self.history_steps - 1]
        agent_mask = data["agent"]["valid_mask"][:, :, : self.history_steps]
        polygon_center = data["map"]["polygon_center"]
        polygon_mask = data["map"]["valid_mask"]
        agent_types = data["agent"]["category"]
        bs, A = agent_pos.shape[0:2]

        position = torch.cat([agent_pos, polygon_center[..., :2]], dim=1)
        angle = torch.cat([agent_heading, polygon_center[..., 2]], dim=1)
        angle = (angle + math.pi) % (2 * math.pi) - math.pi
        pos = torch.cat([position, angle.unsqueeze(-1)], dim=-1)

        agent_key_padding = ~(agent_mask.any(-1))
        polygon_key_padding = ~(polygon_mask.any(-1))
        key_padding_mask = torch.cat([agent_key_padding, polygon_key_padding], dim=-1)

        x_agent = self.agent_encoder(data)
        x_agent = x_agent + self.agent_type_emb(agent_types.clamp(min=0, max=9).long())  # ← 所有agent加
        x_polygon = self.map_encoder(data)
        x_static, static_pos, static_key_padding = self.static_objects_encoder(data)

        x = torch.cat([x_agent, x_polygon, x_static], dim=1)
        pos = torch.cat([pos, static_pos], dim=1)
        pos_xy = pos[..., :2]
        key_padding_mask = torch.cat([key_padding_mask, static_key_padding], dim=-1)

        x = x + self.pos_emb(pos)

        x_trans = x
        for blk in self.transformer_blocks:
            x_trans = blk(x_trans, key_padding_mask=key_padding_mask, return_attn_weights=False)

        if self.use_gnn:
            x_gnn = x
            enable_gnn = self.global_step > 12000  # ← 恢复12000

            dist = torch.cdist(pos_xy, pos_xy)
            dist = dist / (dist.std(dim=-1, keepdim=True) + 1e-6)

            if enable_gnn or not self.training:
                for blk in self.gnn_blocks:
                    x_gnn = blk(x_gnn, pos_xy, key_padding_mask,
                                dist=dist,
                                training=self.training,
                                global_step=self.global_step,
                                dist_bias_alpha_veh=self.dist_bias_alpha_veh,
                                dist_bias_alpha_ped=self.dist_bias_alpha_ped,
                                agent_types = agent_types,
                                data = data)

                gate = torch.tanh(self.gnn_gate)
                x_gnn = gate * x_gnn
            else:
                x_gnn = x_gnn * 0.0

            x = x_trans + x_gnn
        else:
            x = x_trans

        x = self.norm(x)

        prediction = self.agent_predictor(x[:, 1:A])

        ref_line_available = data["reference_line"]["position"].shape[1] > 0
        if ref_line_available:
            trajectory, probability = self.planning_decoder(
                data, {"enc_emb": x, "enc_key_padding_mask": key_padding_mask}
            )
        else:
            trajectory, probability = None, None

        out = {"trajectory": trajectory, "probability": probability, "prediction": prediction}

        if self.use_hidden_proj:
            out["hidden"] = self.hidden_proj(x[:, 0])

        if self.ref_free_traj:
            ref_free_traj = self.ref_free_decoder(x[:, 0]).reshape(bs, self.future_steps, 4)
            out["ref_free_trajectory"] = ref_free_traj

        if not self.training:
            if self.ref_free_traj:
                ref_free_traj_angle = torch.arctan2(
                    ref_free_traj[..., 3], ref_free_traj[..., 2]
                )
                ref_free_traj = torch.cat(
                    [ref_free_traj[..., :2], ref_free_traj_angle.unsqueeze(-1)], dim=-1
                )
                out["output_ref_free_trajectory"] = ref_free_traj
            output_prediction = torch.cat(
                [
                    prediction[..., :2] + agent_pos[:, 1:A, None],
                    torch.atan2(prediction[..., 3], prediction[..., 2]).unsqueeze(-1)
                    + agent_heading[:, 1:A, None, None],
                    prediction[..., 4:6],
                ],
                dim=-1,
            )
            out["output_prediction"] = output_prediction
            if trajectory is not None:
                r_padding_mask = ~data["reference_line"]["valid_mask"].any(-1)
                probability.masked_fill_(r_padding_mask.unsqueeze(-1), -1e6)
                angle = torch.atan2(trajectory[..., 3], trajectory[..., 2])
                out_trajectory = torch.cat(
                    [trajectory[..., :2], angle.unsqueeze(-1)], dim=-1
                )
                bs, R, M, T, _ = out_trajectory.shape
                flattened_probability = probability.reshape(bs, R * M)
                best_trajectory = out_trajectory.reshape(bs, R * M, T, -1)[
                    torch.arange(bs), flattened_probability.argmax(-1)
                ]
                out["output_trajectory"] = best_trajectory
                out["candidate_trajectories"] = out_trajectory
            else:
                out["output_trajectory"] = out["output_ref_free_trajectory"]
                out["probability"] = torch.zeros(1, 0, 0)
                out["candidate_trajectories"] = torch.zeros(
                    1, 0, 0, self.future_steps, 3
                )
        return out
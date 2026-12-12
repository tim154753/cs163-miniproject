"""Goal-point conditioned wrapper around ViNT.

Uses both ViNT's visual context/goal-image features and the 2D metric goal vector
(forward, left in meters) to predict 5 waypoints in 0.8 m model units.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from vint import STEP, WAYPOINTS, load_model, prepare


class GoalViNT(nn.Module):
    """Wraps pretrained ViNT with a metric goal-point residual branch."""

    def __init__(self, vint_model, goal_dropout=0.2):
        super().__init__()
        self.vint = vint_model
        self.goal_dropout = goal_dropout
        self.goal_mlp = nn.Sequential(
            nn.Linear(5, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        self.res_head = nn.Sequential(
            nn.Linear(32 + 64, 64),
            nn.ReLU(),
            nn.Linear(64, WAYPOINTS * 2),
        )
        nn.init.zeros_(self.res_head[-1].weight)
        nn.init.zeros_(self.res_head[-1].bias)

    def forward(self, obs, goal_img, goal_pt):
        """obs [B, 18, 64, 85], goal_img [B, 3, 64, 85], goal_pt [B, 2] in meters -> [B, 5, 2] in 0.8 m units."""
        current = obs[:, 3 * self.vint.context_size:]
        goal_enc = self.vint.compress_goal_enc(
            self.vint.encode(self.vint.goal_encoder, torch.cat([current, goal_img], dim=1))
        ).unsqueeze(1)
        frames = torch.cat(torch.split(obs, 3, dim=1), dim=0)
        obs_enc = self.vint.compress_obs_enc(self.vint.encode(self.vint.obs_encoder, frames))
        obs_enc = obs_enc.reshape(self.vint.context_size + 1, -1, self.vint.obs_encoding_size).transpose(0, 1)
        final = self.vint.decoder(torch.cat([obs_enc, goal_enc], dim=1))  # [B, 32]
        action = self.vint.action_predictor(final).reshape(len(obs), self.vint.len_traj_pred, 4)
        base_pos = torch.cumsum(action[..., :2], dim=1)

        dist = torch.sqrt((goal_pt ** 2).sum(dim=-1, keepdim=True) + 1e-6)
        unit_dir = goal_pt / dist
        scaled_dist = torch.clamp(dist, max=20.0) / 10.0
        g_feat = self.goal_mlp(torch.cat([unit_dir, scaled_dist, goal_pt / 10.0], dim=-1))
        if self.training and self.goal_dropout > 0:
            keep = (torch.rand(len(obs), 1, device=obs.device) >= self.goal_dropout).float()
            g_feat = g_feat * keep
        delta = self.res_head(torch.cat([final, g_feat], dim=-1)).reshape(len(obs), WAYPOINTS, 2)
        return base_pos + delta


class GoalWaypoints(nn.Module):
    """ONNX-exportable wrapper for GoalViNT: raw simulator inputs -> waypoints [1, 5, 2] in meters."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, goal_image, goal):
        obs, target_img = prepare(images, goal_image)
        return self.model(obs, target_img, goal) * STEP


def load_goal_model(checkpoint=None, device="cpu"):
    """Load GoalViNT initialized from vint.pt, optionally loading a GoalViNT state_dict checkpoint."""
    model = GoalViNT(load_model(device="cpu"))
    if checkpoint:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device)

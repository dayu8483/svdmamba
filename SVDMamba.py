import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from Mamba2 import Mamba2, ssd, get_device, RMSNorm


class DifferentiableSVDPruning(nn.Module):
    def __init__(self, initial_rank, min_rank_ratio=0.1, temperature=1, threshold_init=0.0):
        super().__init__()
        self.initial_rank = initial_rank
        self.min_rank = max(1, int(initial_rank * min_rank_ratio))
        self.temperature = temperature
        self.importance_scores = nn.Parameter(torch.linspace(0.2, 0.8, initial_rank))
        self.threshold = nn.Parameter(torch.tensor(threshold_init))

    def forward(self, sigma, U, V):
        mask = torch.sigmoid((self.importance_scores - self.threshold) / self.temperature)
        pruned_sigma = sigma * mask
        A_pruned = U @ (torch.diag(pruned_sigma) @ V)
        effective_rank = (mask > 0.5).float().sum()
        return A_pruned, mask, effective_rank


class SVDParamSSM(nn.Module):
    def __init__(self, d_model, d_state, headdim=16, chunk_size=8,
                 expand=2, rank_ratio=0.5, use_pruning=True,
                 temperature=0.5, threshold_init=0.0, use_full_A=False):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = expand * d_model
        self.nheads = (expand * d_model) // headdim
        self.headdim = headdim
        self.chunk_size = chunk_size
        self.device = get_device()
        self.use_full_A = use_full_A

        self.rank = max(1, int(d_state * rank_ratio))
        self.use_pruning = use_pruning

        if use_full_A:
            # 全秩模式：直接学习状态转移矩阵
            self.A_raw = nn.Parameter(torch.randn(d_state, d_state) * 0.1)
        else:
            self.U = nn.Parameter(torch.randn(d_state, self.rank))
            self.log_sigma = nn.Parameter(torch.zeros(self.rank))
            self.sigma_max = 0.9
            self.V = nn.Parameter(torch.randn(self.rank, d_state))
            if use_pruning:
                self.pruner = DifferentiableSVDPruning(self.rank, temperature=temperature, threshold_init=threshold_init)

        d_in_proj = 2 * self.d_inner + 2 * self.d_state + self.nheads
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=False, device=self.device)

        self.d_conv = 4
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner + 2 * self.d_state,
            out_channels=self.d_inner + 2 * self.d_state,
            kernel_size=self.d_conv,
            groups=self.d_inner + 2 * self.d_state,
            padding=self.d_conv - 1,
            device=self.device,
        )

        self.dt_bias = nn.Parameter(torch.zeros(self.nheads, device=self.device))
        self.D = nn.Parameter(torch.ones(self.nheads, device=self.device))

        self.norm = RMSNorm(self.d_inner, device=self.device)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False, device=self.device)

        if not use_full_A:
            with torch.no_grad():
                nn.init.orthogonal_(self.U)
                nn.init.orthogonal_(self.V)

    def get_A_matrix(self):
        if self.use_full_A:
            A = torch.tanh(self.A_raw)
            mask = torch.ones(self.d_state, device=self.device)
            effective_rank = torch.tensor(self.d_state, device=self.device)
            return A, mask, effective_rank
        else:
            sigma = self.sigma_max * torch.sigmoid(self.log_sigma)
            if self.use_pruning:
                A, mask, effective_rank = self.pruner(sigma, self.U, self.V)
                self._current_effective_rank = effective_rank
                return A, mask, effective_rank
            else:
                A = self.U @ (torch.diag(sigma) @ self.V)
                mask = torch.ones_like(sigma)
                effective_rank = torch.tensor(self.rank, device=self.device)
                return A, mask, effective_rank

    def forward(self, u: torch.Tensor, return_info: bool = False):
        original_seq_len = u.shape[1]

        if original_seq_len % self.chunk_size != 0:
            pad_len = self.chunk_size - (original_seq_len % self.chunk_size)
            if original_seq_len >= 4:
                pad_values = torch.mean(u[:, :5], dim=1, keepdim=True)
                pad = pad_values.repeat(1, pad_len, 1)
            else:
                pad = u[:, :1].repeat(1, pad_len, 1)
            u = torch.cat([pad, u], dim=1)

        seq_len = u.shape[1]

        zxbcdt = self.in_proj(u)

        z = zxbcdt[:, :, :self.d_inner]
        xBC = zxbcdt[:, :, self.d_inner:self.d_inner + self.d_inner + 2 * self.d_state]
        dt = zxbcdt[:, :, -self.nheads:]

        dt = F.softplus(dt + self.dt_bias)

        xBC_t = xBC.transpose(1, 2)
        xBC = self.conv1d(xBC_t).transpose(1, 2)[:, :seq_len, :]
        xBC = F.silu(xBC)

        x = xBC[:, :, :self.d_inner]
        B = xBC[:, :, self.d_inner:self.d_inner + self.d_state]
        C = xBC[:, :, -self.d_state:]

        x = x.view(x.shape[0], seq_len, self.nheads, self.headdim)

        A_matrix, mask, effective_rank = self.get_A_matrix()

        _, S, _ = torch.svd(A_matrix)
        if len(S) >= self.nheads:
            A_values = S[:self.nheads]
        else:
            A_values = torch.cat([S, torch.zeros(self.nheads - len(S), device=self.device)])

        A_diag = -torch.exp(A_values.unsqueeze(0).unsqueeze(0))

        A_dt = A_diag * dt
        x_dt = x * dt.unsqueeze(-1)

        B_reshaped = B.unsqueeze(2)
        C_reshaped = C.unsqueeze(2)

        y = ssd(
            x=x_dt,
            A=A_dt,
            B=B_reshaped,
            C=C_reshaped,
            chunk_size=self.chunk_size,
            device=self.device,
        )

        D_expanded = self.D.unsqueeze(0).unsqueeze(0).unsqueeze(-1)
        y = y + x * D_expanded

        y = y.reshape(y.shape[0], seq_len, self.d_inner)

        y = self.norm(y, z)
        y = self.out_proj(y)

        if original_seq_len != seq_len:
            pad_len = seq_len - original_seq_len
            y = y[:, pad_len:, :]

        if return_info:
            spec_norm = torch.linalg.matrix_norm(A_matrix, 2).item()
            soft_eff_rank = mask.sum().item()
            eff_rank = round(soft_eff_rank)
            if self.use_full_A:
                delta_u = 0.0
                delta_v = 0.0
            else:
                I_rank = torch.eye(self.rank, device=self.device)
                delta_u = torch.norm(self.U.t() @ self.U - I_rank, p='fro').item()
                delta_v = torch.norm(self.V @ self.V.t() - I_rank, p='fro').item()
            info = {
                'spec_norm': spec_norm,
                'eff_rank': eff_rank,
                'soft_eff_rank': soft_eff_rank,
                'delta_u': delta_u,
                'delta_v': delta_v,
            }
            return y, info
        return y


class SVDMamba(nn.Module):
    def __init__(self, input_channels, num_classes, num_layers=2, d_model=128,
                 d_state=16, use_pruning=True, use_tucker=True, use_fusion=True,
                 rank_ratio=0.5, temperature=0.5, threshold_init=0.0,
                 use_full_A=False, local_position='after'):
        super().__init__()
        self.input_channels = input_channels
        self.d_model = d_model
        self.use_pruning = use_pruning
        self.use_tucker = use_tucker
        self.use_fusion = use_fusion
        self.rank_ratio = rank_ratio
        self.local_position = local_position
        self.use_full_A = use_full_A

        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, 128, 3, 1, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )

        self.proj = nn.Linear(128, d_model)

        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'svd_ssm': SVDParamSSM(
                    d_model=d_model,
                    d_state=d_state,
                    use_pruning=use_pruning,
                    rank_ratio=rank_ratio,
                    temperature=temperature,
                    threshold_init=threshold_init,
                    use_full_A=use_full_A,
                ),
                'norm1': nn.LayerNorm(d_model),
                'norm2': nn.LayerNorm(d_model),
                'mlp': nn.Sequential(
                    nn.Linear(d_model, d_model * 2),
                    nn.GELU(),
                    nn.Linear(d_model * 2, d_model)
                )
            }) for _ in range(num_layers)
        ])

        if use_tucker:
            self.tucker_head = nn.Sequential(
                TuckerConv3d(in_chans=d_model, out_chans=d_model // 2,
                             kernel_size=(3, 3, 3)),
                nn.BatchNorm3d(d_model // 2),
                nn.GELU(),
                TuckerConv3d(in_chans=d_model // 2, out_chans=d_model // 2,
                             kernel_size=(5, 5, 5)),
                nn.BatchNorm3d(d_model // 2),
                nn.GELU(),
                TuckerConv3d(in_chans=d_model // 2, out_chans=d_model,
                             kernel_size=(7, 7, 7)),
            )
        else:
            self.tucker_head = None

        if use_fusion:
            self.fusion = AdaptiveFeatureFusion(d_model)
        else:
            self.fusion = None

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, num_classes)
        )

        self.register_buffer('effective_ranks', torch.zeros(num_layers))
        self.register_buffer('fusion_gates', torch.zeros(2))

    def _apply_tucker(self, z_spatial):
        # z_spatial: (B, H, W, d_model)
        B, H, W, C = z_spatial.shape
        z_local = z_spatial.permute(0, 3, 1, 2).unsqueeze(2)  # (B, d_model, 1, H, W)
        z_local = self.tucker_head(z_local).squeeze(2).permute(0, 2, 3, 1)  # (B, H, W, d_model)
        return z_local

    def _run_ssm(self, z_tokens, return_info=False):
        B, L, C = z_tokens.shape
        z_residual = z_tokens
        all_infos = []
        for i, layer in enumerate(self.layers):
            z_norm = layer['norm1'](z_residual)
            if return_info:
                z_ssm, info = layer['svd_ssm'](z_norm, return_info=True)
                all_infos.append(info)
            else:
                z_ssm = layer['svd_ssm'](z_norm)
            z_ssm = z_ssm + z_residual
            z_norm2 = layer['norm2'](z_ssm)
            z_mlp = layer['mlp'](z_norm2)
            z_residual = z_mlp + z_ssm

            if self.use_pruning and hasattr(layer['svd_ssm'], '_current_effective_rank'):
                self.effective_ranks[i] = layer['svd_ssm']._current_effective_rank

        if return_info:
            return z_residual, all_infos
        return z_residual

    def forward(self, x, visualize=False, return_info=False):
        if x.dim() == 5:
            x = x.squeeze(1) if x.shape[1] == 1 else x[:, 0]
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if x.shape[1] != self.input_channels:
            if x.shape[3] == self.input_channels:
                x = x.permute(0, 3, 1, 2)
            elif x.shape[2] == self.input_channels:
                x = x.permute(0, 2, 1, 3)

        x = self.stem(x)  # (B, C, H, W)
        B, C, H, W = x.shape
        x_flat = x.permute(0, 2, 3, 1).reshape(B, H * W, C)  # (B, HW, C)
        z_spatial = self.proj(x_flat).reshape(B, H, W, self.d_model)

        all_infos = []

        if self.local_position == 'before':
            if self.use_tucker:
                z_local = self._apply_tucker(z_spatial)
            else:
                z_local = z_spatial
            z_tokens = z_local.reshape(B, H * W, self.d_model)
            if return_info:
                z_global_tokens, all_infos = self._run_ssm(z_tokens, True)
            else:
                z_global_tokens = self._run_ssm(z_tokens, False)
            z_global = z_global_tokens.reshape(B, H, W, self.d_model)
        elif self.local_position == 'parallel':
            z_tokens = z_spatial.reshape(B, H * W, self.d_model)
            if return_info:
                z_global_tokens, all_infos = self._run_ssm(z_tokens, True)
            else:
                z_global_tokens = self._run_ssm(z_tokens, False)
            z_global = z_global_tokens.reshape(B, H, W, self.d_model)
            if self.use_tucker:
                z_local = self._apply_tucker(z_spatial)
            else:
                z_local = z_spatial
        else:  # 'after'
            z_tokens = z_spatial.reshape(B, H * W, self.d_model)
            if return_info:
                z_global_tokens, all_infos = self._run_ssm(z_tokens, True)
            else:
                z_global_tokens = self._run_ssm(z_tokens, False)
            z_global = z_global_tokens.reshape(B, H, W, self.d_model)
            if self.use_tucker:
                z_local = self._apply_tucker(z_global)
            else:
                z_local = z_global

        if self.use_fusion:
            z_out, gates = self.fusion(z_global, z_local)
            self.fusion_gates = gates.mean(dim=0)
        else:
            if self.use_tucker:
                z_out = z_global + z_local
            else:
                z_out = z_global

        features = z_out.mean(dim=[1, 2])
        logits = self.classifier(features)

        if return_info:
            return logits, all_infos
        elif visualize:
            return logits, {
                'global': z_global.detach(),
                'local': z_local.detach(),
                'combined': z_out.detach(),
                'gates': gates.detach() if self.use_fusion else None
            }
        else:
            return logits


class TuckerConv3d(nn.Module):
    def __init__(self, in_chans, out_chans, kernel_size=(3, 3, 3), rank_ratio=0.25):
        super().__init__()
        self.kernel_size = kernel_size
        k1, k2, k3 = kernel_size
        rank1 = max(1, int(k1 * rank_ratio))
        rank2 = max(1, int(k2 * rank_ratio))
        rank3 = max(1, int(k3 * rank_ratio))

        self.core = nn.Parameter(torch.randn(rank1, rank2, rank3, in_chans, out_chans))
        self.factor1 = nn.Parameter(torch.randn(k1, rank1))
        self.factor2 = nn.Parameter(torch.randn(k2, rank2))
        self.factor3 = nn.Parameter(torch.randn(k3, rank3))

    def forward(self, x):
        kernel = torch.einsum('pqrio,ap->aqrio', self.core, self.factor1)
        kernel = torch.einsum('aqrio,bq->abrio', kernel, self.factor2)
        kernel = torch.einsum('abrio,cr->abcio', kernel, self.factor3)
        kernel = kernel.permute(4, 3, 0, 1, 2)
        return F.conv3d(x, kernel, padding=[i // 2 for i in self.kernel_size])


class AdaptiveFeatureFusion(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.gate_net = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2),
            nn.Softmax(dim=-1)
        )
        self.transform_global = nn.Linear(d_model, d_model)
        self.transform_local = nn.Linear(d_model, d_model)

    def forward(self, global_feat, local_feat):
        batch, h, w, _ = global_feat.shape
        global_desc = F.adaptive_avg_pool2d(
            global_feat.permute(0, 3, 1, 2), (1, 1)
        ).view(batch, self.d_model)
        local_desc = F.adaptive_avg_pool2d(
            local_feat.permute(0, 3, 1, 2), (1, 1)
        ).view(batch, self.d_model)
        desc_cat = torch.cat([global_desc, local_desc], dim=-1)
        gates = self.gate_net(desc_cat)
        global_trans = self.transform_global(global_feat)
        local_trans = self.transform_local(local_feat)
        gate_global = gates[:, 0].view(batch, 1, 1, 1)
        gate_local = gates[:, 1].view(batch, 1, 1, 1)
        fused_feat = gate_global * global_trans + gate_local * local_trans
        return fused_feat, gates

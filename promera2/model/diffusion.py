# Adapted from Boltz (https://github.com/jwohlwend/boltz), MIT License; see NOTICE.
# started from code from https://github.com/lucidrains/alphafold3-pytorch, MIT License, Copyright (c) 2024 Phil Wang

from __future__ import annotations

from einops import rearrange
import torch
from torch import nn
from torch.nn import Module

from .layers.attention import build_atom_3d_rope, center_3d_rope_positions
from .encoders import (
    AtomAttentionDecoder,
    AtomAttentionEncoder,
    PairwiseConditioning,
    SingleConditioning,
    atom_to_token_membership,
)
from .transformers import DiffusionTransformer
from .utils import LinearNoBias


def mean_noisy_positions_by_token(r_noisy, feats, multiplicity):
    """Mean coordinate of the atoms of each token.

    Returns the positions and a mask of the tokens that have atoms; padded
    atoms do not count, and tokens without atoms get a zero position.
    """
    num_tokens = feats["token_pad_mask"].shape[-1]
    atom_membership = atom_to_token_membership(feats, num_tokens, multiplicity)
    counts = atom_membership.sum(dim=1)
    weights = atom_membership / counts.clamp_min(1.0).unsqueeze(1)
    token_positions = torch.bmm(weights.transpose(1, 2), r_noisy.float())
    valid_tokens = (counts > 0) & feats["token_pad_mask"].bool().repeat_interleave(
        multiplicity, 0
    )
    token_positions = torch.where(
        valid_tokens.unsqueeze(-1), token_positions, torch.zeros_like(token_positions)
    )
    return token_positions, valid_tokens


def masked_3d_rope(positions, mask, **spectrum):
    """Rotary (cos, sin) of positions centered on their mask.

    Masked entries get the identity rotation.
    """
    cos, sin = build_atom_3d_rope(center_3d_rope_positions(positions, mask), **spectrum)
    mask = mask.unsqueeze(-1)
    cos = torch.where(mask, cos, torch.ones_like(cos))
    sin = torch.where(mask, sin, torch.zeros_like(sin))
    return cos, sin


class DiffusionModule(Module):
    """Score model: atom encoder, token transformer and atom decoder.

    All three attend with 3D rotary embeddings of the noisy coordinates: the
    atom transformers of the atom positions, the token transformer of the mean
    atom position of each token.
    """

    def __init__(
        self,
        token_s: int,
        token_z: int,
        atom_s: int,
        atom_z: int,
        atoms_per_window_queries: int,
        atoms_per_window_keys: int,
        atom_feature_dim: int,
        dim_fourier: int,
        atom_encoder_depth: int,
        atom_encoder_heads: int,
        token_transformer_depth: int,
        token_transformer_heads: int,
        atom_decoder_depth: int,
        atom_decoder_heads: int,
        conditioning_transition_layers: int,
        atom_rope_spatial_pairs_per_axis: int,
        atom_rope_spatial_base_frequency: float,
        atom_rope_spatial_frequency_scale: float,
        token_rope_spatial_pairs_per_axis: int,
        token_rope_spatial_base_frequency: float,
        token_rope_spatial_frequency_scale: float,
    ) -> None:

        super().__init__()

        # The decoder reuses the encoder's phases, so both have the same heads.
        self.atom_rope_spectrum = dict(
            head_dim=atom_s // atom_encoder_heads,
            spatial_pairs_per_axis=atom_rope_spatial_pairs_per_axis,
            spatial_base_frequency=atom_rope_spatial_base_frequency,
            spatial_frequency_scale=atom_rope_spatial_frequency_scale,
        )
        self.token_rope_spectrum = dict(
            head_dim=(2 * token_s) // token_transformer_heads,
            spatial_pairs_per_axis=token_rope_spatial_pairs_per_axis,
            spatial_base_frequency=token_rope_spatial_base_frequency,
            spatial_frequency_scale=token_rope_spatial_frequency_scale,
        )

        self.single_conditioner = SingleConditioning(
            token_s=token_s,
            dim_fourier=dim_fourier,
            num_transitions=conditioning_transition_layers,
        )
        self.pairwise_conditioner = PairwiseConditioning(
            token_z=token_z,
            num_transitions=conditioning_transition_layers,
        )

        self.atom_attention_encoder = AtomAttentionEncoder(
            atom_s=atom_s,
            atom_z=atom_z,
            token_s=token_s,
            token_z=token_z,
            atoms_per_window_queries=atoms_per_window_queries,
            atoms_per_window_keys=atoms_per_window_keys,
            atom_feature_dim=atom_feature_dim,
            atom_encoder_depth=atom_encoder_depth,
            atom_encoder_heads=atom_encoder_heads,
        )

        self.s_to_a_linear = nn.Sequential(
            nn.LayerNorm(2 * token_s), LinearNoBias(2 * token_s, 2 * token_s)
        )

        self.token_transformer = DiffusionTransformer(
            dim=2 * token_s,
            dim_single_cond=2 * token_s,
            dim_pairwise=token_z,
            depth=token_transformer_depth,
            heads=token_transformer_heads,
            packed_projection=True,
        )

        self.a_norm = nn.LayerNorm(2 * token_s)

        self.atom_attention_decoder = AtomAttentionDecoder(
            atom_s=atom_s,
            atom_z=atom_z,
            token_s=token_s,
            attn_window_queries=atoms_per_window_queries,
            attn_window_keys=atoms_per_window_keys,
            atom_decoder_depth=atom_decoder_depth,
            atom_decoder_heads=atom_decoder_heads,
        )

    def forward(
        self,
        s_inputs,
        z_trunk,
        r_noisy,
        times,
        relative_position_encoding,
        feats,
        multiplicity,
        model_cache=None,
    ):
        # The phases follow the noisy coordinates, so they are rebuilt at every
        # call and for each of the `multiplicity` samples.
        with torch.autocast(device_type=r_noisy.device.type, enabled=False):
            atom_mask = feats["atom_pad_mask"].bool().repeat_interleave(multiplicity, 0)
            atom_rope = masked_3d_rope(r_noisy, atom_mask, **self.atom_rope_spectrum)
            token_positions, token_mask = mean_noisy_positions_by_token(r_noisy, feats, multiplicity)
            token_cos, token_sin = masked_3d_rope(token_positions, token_mask, **self.token_rope_spectrum)
            token_rope = (token_cos, token_sin, token_cos, token_sin)

        s = self.single_conditioner(
            times=times,
            s_inputs=s_inputs.repeat_interleave(multiplicity, 0),
        )

        # After the first call the cache holds every projection of z.
        z = None
        if not model_cache:
            z = self.pairwise_conditioner(
                z_trunk=z_trunk,
                token_rel_pos_feats=relative_position_encoding,
            )

        a, q_skip, c_skip, p_skip, to_keys = self.atom_attention_encoder(
            feats=feats,
            z=z,
            r=r_noisy,
            multiplicity=multiplicity,
            model_cache=model_cache,
            rope=atom_rope,
        )

        # The token transformer runs in float32 whatever the caller's autocast
        # context.
        with torch.autocast(device_type=a.device.type, enabled=False):
            a = a.float()
            s = s.float()
            if z is not None:
                z = z.float()

            a = a + self.s_to_a_linear(s)
            mask = feats["token_pad_mask"].repeat_interleave(multiplicity, 0)
            a = self.token_transformer(
                a,
                mask=mask.float(),
                s=s,
                z=z,  # z is expanded with multiplicity after bias projection
                multiplicity=multiplicity,
                model_cache=model_cache,
                rope=token_rope,
            )
            a = self.a_norm(a)

        return self.atom_attention_decoder(
            a=a,
            q=q_skip,
            c=c_skip,
            p=p_skip,
            feats=feats,
            multiplicity=multiplicity,
            to_keys=to_keys,
            model_cache=model_cache,
            rope=atom_rope,
        )


class AtomDiffusion(Module):
    """EDM preconditioning (Karras et al. 2022) around the score model."""

    def __init__(self, sigma_data, **score_model_args):
        super().__init__()
        self.sigma_data = sigma_data
        self.score_model = DiffusionModule(**score_model_args)

    def c_skip(self, sigma):
        return (self.sigma_data**2) / (sigma**2 + self.sigma_data**2)

    def c_out(self, sigma):
        return sigma * self.sigma_data / torch.sqrt(self.sigma_data**2 + sigma**2)

    def c_in(self, sigma):
        return 1 / torch.sqrt(sigma**2 + self.sigma_data**2)

    def c_noise(self, sigma):
        return torch.log((sigma / self.sigma_data).clamp(min=1e-20)) * 0.25

    def forward(self, noised_atom_coords, sigma, **conditioning):
        """Denoise coordinates at the noise levels `sigma` ([batch]), in float32.

        `conditioning` holds the other inputs of the score model.
        """
        device_type = noised_atom_coords.device.type

        with torch.autocast(device_type=device_type, enabled=False):
            noised_atom_coords = noised_atom_coords.float()
            sigma = sigma.float()

            padded_sigma = rearrange(sigma, "b -> b 1 1")
            r_noisy = self.c_in(padded_sigma) * noised_atom_coords
            noise_times = self.c_noise(sigma)

        r_update = self.score_model(
            r_noisy=r_noisy,
            times=noise_times,
            **conditioning,
        )

        with torch.autocast(device_type=device_type, enabled=False):
            return self.c_skip(padded_sigma) * noised_atom_coords + self.c_out(padded_sigma) * r_update.float()

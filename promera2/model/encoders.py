# Adapted from Boltz (https://github.com/jwohlwend/boltz), MIT License; see NOTICE.
# started from code from https://github.com/lucidrains/alphafold3-pytorch, MIT License, Copyright (c) 2024 Phil Wang
from functools import partial
from math import pi

from einops import rearrange
import torch
from torch import nn
from torch.nn import Module, ModuleList
from torch.nn.functional import one_hot

from tinyprot.feature import _ntoks

from .layers.transition import Transition
from .transformers import AtomTransformer
from .utils import Float32LinearNoBias, LinearNoBias


def atom_to_token_membership(feats, num_tokens, multiplicity=1):
    """One-hot [B * multiplicity, atoms, tokens]; padded atoms belong to no token."""
    membership = one_hot(feats["atom_to_token"].long(), num_classes=num_tokens).bool()
    membership = membership & feats["atom_pad_mask"].bool().unsqueeze(-1)
    return membership.repeat_interleave(multiplicity, 0).float()


class FourierEmbedding(Module):
    """Fixed random Fourier features of the noise level."""

    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(1, dim)
        torch.nn.init.normal_(self.proj.weight, mean=0, std=1)
        torch.nn.init.normal_(self.proj.bias, mean=0, std=1)
        self.proj.requires_grad_(False)

    def forward(
        self,
        times,
    ):
        times = rearrange(times, "b -> b 1")
        rand_proj = self.proj(times)
        return torch.cos(2 * pi * rand_proj)


class RelativePositionEncoder(Module):
    """Embeds the clipped residue, token and chain offsets of every token pair."""

    def __init__(self, token_z, r_max=32, s_max=2):
        super().__init__()
        self.r_max = r_max
        self.s_max = s_max
        self.linear_layer = LinearNoBias(4 * (r_max + 1) + 2 * (s_max + 1) + 1, token_z)

    def forward(self, feats):
        b_same_chain = torch.eq(
            feats["asym_id"][:, :, None], feats["asym_id"][:, None, :]
        )
        b_same_residue = torch.eq(
            feats["residue_index"][:, :, None], feats["residue_index"][:, None, :]
        )
        b_same_entity = torch.eq(
            feats["entity_id"][:, :, None], feats["entity_id"][:, None, :]
        )

        d_residue = torch.clip(
            feats["residue_index"][:, :, None]
            - feats["residue_index"][:, None, :]
            + self.r_max,
            0,
            2 * self.r_max,
        )
        d_residue = torch.where(
            b_same_chain, d_residue, torch.zeros_like(d_residue) + 2 * self.r_max + 1
        )
        a_rel_pos = one_hot(d_residue, 2 * self.r_max + 2)

        d_token = torch.clip(
            feats["token_index"][:, :, None]
            - feats["token_index"][:, None, :]
            + self.r_max,
            0,
            2 * self.r_max,
        )
        d_token = torch.where(
            b_same_chain & b_same_residue,
            d_token,
            torch.zeros_like(d_token) + 2 * self.r_max + 1,
        )
        a_rel_token = one_hot(d_token, 2 * self.r_max + 2)

        d_chain = torch.clip(
            feats["sym_id"][:, :, None] - feats["sym_id"][:, None, :] + self.s_max,
            0,
            2 * self.s_max,
        )
        d_chain = torch.where(
            b_same_chain, torch.zeros_like(d_chain) + 2 * self.s_max + 1, d_chain
        )
        a_rel_chain = one_hot(d_chain, 2 * self.s_max + 2)

        p = self.linear_layer(
            torch.cat(
                [
                    a_rel_pos.float(),
                    a_rel_token.float(),
                    b_same_entity.unsqueeze(-1).float(),
                    a_rel_chain.float(),
                ],
                dim=-1,
            )
        )
        return p


class SingleConditioning(Module):
    """Token conditioning of the score model: the inputs plus the noise level."""

    def __init__(
        self,
        token_s,
        dim_fourier,
        num_transitions,
        transition_expansion_factor=2,
    ):
        super().__init__()
        input_dim = token_s + 2 * _ntoks + 2
        self.norm_single = nn.LayerNorm(input_dim)
        self.single_embed = nn.Linear(input_dim, 2 * token_s)
        self.fourier_embed = FourierEmbedding(dim_fourier)
        self.norm_fourier = nn.LayerNorm(dim_fourier)
        self.fourier_to_single = LinearNoBias(dim_fourier, 2 * token_s)

        transitions = ModuleList([])
        for _ in range(num_transitions):
            transition = Transition(
                dim=2 * token_s, hidden=transition_expansion_factor * 2 * token_s
            )
            transitions.append(transition)

        self.transitions = transitions

    def forward(
        self,
        *,
        times,
        s_inputs,
    ):
        s = self.single_embed(self.norm_single(s_inputs))
        fourier_embed = self.fourier_embed(times)
        normed_fourier = self.norm_fourier(fourier_embed)
        fourier_to_single = self.fourier_to_single(normed_fourier)

        s = rearrange(fourier_to_single, "b d -> b 1 d") + s

        for transition in self.transitions:
            s = transition(s) + s

        return s


class PairwiseConditioning(Module):
    """Pair conditioning of the score model: the trunk pair plus relative positions."""

    def __init__(self, token_z, num_transitions, transition_expansion_factor=2):
        super().__init__()

        # Input: the trunk pair and the relative-position encoding, token_z channels each.
        self.dim_pairwise_init_proj = nn.Sequential(nn.LayerNorm(2 * token_z), LinearNoBias(2 * token_z, token_z))

        transitions = ModuleList([])
        for _ in range(num_transitions):
            transition = Transition(
                dim=token_z, hidden=transition_expansion_factor * token_z
            )
            transitions.append(transition)

        self.transitions = transitions

    def forward(
        self,
        z_trunk,
        token_rel_pos_feats,
    ):
        z = torch.cat((z_trunk, token_rel_pos_feats), dim=-1)
        z = self.dim_pairwise_init_proj(z)

        for transition in self.transitions:
            z = transition(z) + z

        return z


def get_indexing_matrix(K, W, H, device):
    assert W % 2 == 0
    assert H % (W // 2) == 0

    h = H // (W // 2)
    assert h % 2 == 0

    arange = torch.arange(2 * K, device=device)
    index = ((arange.unsqueeze(0) - arange.unsqueeze(1)) + h // 2).clamp(
        min=0, max=h + 1
    )
    index = index.view(K, 2, 2 * K)[:, 0, :]
    onehot = one_hot(index, num_classes=h + 2)[..., 1:-1].transpose(1, 0)
    return onehot.reshape(2 * K, h * K).float()


def single_to_keys(single, indexing_matrix, W, H):
    B, N, D = single.shape
    K = N // W
    single = single.view(B, 2 * K, W // 2, D)
    return torch.einsum("b j i d, j k -> b k i d", single, indexing_matrix).reshape(
        B, K, H, D
    )


class AtomAttentionEncoder(Module):
    """Embed atoms and average them into tokens.

    Without an atom transformer (the input embedder) the atoms are embedded
    from their reference features alone. With one (the score model, which
    gives the keyword arguments) the noisy coordinates `r` and the pair
    conditioning `z` are added and windowed atom attention runs before
    averaging.
    """

    def __init__(self, atom_s, token_s, atom_feature_dim, *, atom_encoder_depth=0, atom_encoder_heads=None,
                 atom_z=None, token_z=None, atoms_per_window_queries=None, atoms_per_window_keys=None):
        super().__init__()

        atom_feature_dim += 8  # the one-hot hydrogen count

        # ref_pos is part of the atom features: keep this projection in float32.
        self.embed_atom_features = Float32LinearNoBias(atom_feature_dim, atom_s)

        self.structure_prediction = atom_encoder_depth > 0
        if self.structure_prediction:
            self.embed_atompair_ref_pos = Float32LinearNoBias(3, atom_z)
            self.embed_atompair_ref_dist = Float32LinearNoBias(1, atom_z)
            self.embed_atompair_mask = LinearNoBias(1, atom_z)
            self.atoms_per_window_queries = atoms_per_window_queries
            self.atoms_per_window_keys = atoms_per_window_keys

            self.z_to_p_trans = nn.Sequential(
                nn.LayerNorm(token_z), LinearNoBias(token_z, atom_z)
            )

            self.r_to_q_trans = Float32LinearNoBias(3, atom_s)

            self.c_to_p_trans_k = nn.Sequential(
                nn.ReLU(),
                LinearNoBias(atom_s, atom_z),
            )

            self.c_to_p_trans_q = nn.Sequential(
                nn.ReLU(),
                LinearNoBias(atom_s, atom_z),
            )

            self.p_mlp = nn.Sequential(
                nn.ReLU(),
                LinearNoBias(atom_z, atom_z),
                nn.ReLU(),
                LinearNoBias(atom_z, atom_z),
                nn.ReLU(),
                LinearNoBias(atom_z, atom_z),
            )

            self.atom_encoder = AtomTransformer(
                attn_window_queries=atoms_per_window_queries,
                attn_window_keys=atoms_per_window_keys,
                depth=atom_encoder_depth,
                heads=atom_encoder_heads,
                dim=atom_s,
                dim_single_cond=atom_s,
                dim_pairwise=atom_z,
            )

        self.atom_to_token_trans = nn.Sequential(
            LinearNoBias(atom_s, 2 * token_s if self.structure_prediction else token_s),
            nn.ReLU(),
        )

    def forward(
        self,
        feats,
        z=None,
        r=None,
        multiplicity=1,
        model_cache=None,
        rope=None,
    ):
        # Everything here consumes reference or noisy coordinates, so it runs
        # in float32 whatever the caller's autocast context.
        device_type = feats["ref_pos"].device.type
        with torch.autocast(device_type=device_type, enabled=False):
            return self._forward_fp32(
                feats=feats,
                z=z,
                r=r,
                multiplicity=multiplicity,
                model_cache=model_cache,
                rope=rope,
            )

    def _forward_fp32(self, feats, z, r, multiplicity, model_cache, rope):
        if z is not None:
            z = z.float()
        if r is not None:
            r = r.float()

        B, N, _ = feats["ref_pos"].shape
        atom_mask = feats["atom_pad_mask"].bool()
        _, M = feats["restype"].shape

        layer_cache = None
        if model_cache is not None:
            layer_cache = model_cache.setdefault("atomencoder", {})

        if layer_cache:
            # Later diffusion steps: everything below depends on the reference
            # features and the conditioning only.
            q = layer_cache["q"]
            c = layer_cache["c"]
            p = layer_cache["p"]
            to_keys = layer_cache["to_keys"]
        else:
            atom_ref_pos = feats["ref_pos"].float()

            atom_feats = [
                atom_ref_pos,
                feats["ref_charge"].unsqueeze(-1),
                feats["atom_pad_mask"].unsqueeze(-1),
                one_hot(feats["ref_element"], 128),
            ]
            name_chars = one_hot(
                feats["ref_atom_name_chars"], 64
            ).reshape(B, N, 4 * 64)

            name_chars *= feats["atom_is_std"][..., None]  # only use name chars if std
            atom_feats.append(name_chars)
            atom_feats.append(one_hot(feats["ref_hydrogens"], 8))

            atom_feats = torch.cat(atom_feats, dim=-1)

            c = self.embed_atom_features(atom_feats)
            q = c
            p = to_keys = None

            if self.structure_prediction:
                # Pair features p[b, k, w, h]: query atom w of subset k against
                # key atom h of the H key atoms centered on that subset.
                W, H = self.atoms_per_window_queries, self.atoms_per_window_keys
                K = N // W
                keys_indexing_matrix = get_indexing_matrix(K, W, H, c.device)
                to_keys = partial(
                    single_to_keys, indexing_matrix=keys_indexing_matrix, W=W, H=H
                )

                atom_ref_pos_queries = atom_ref_pos.view(B, K, W, 1, 3)
                atom_ref_pos_keys = to_keys(atom_ref_pos).view(B, K, 1, H, 3)

                d = atom_ref_pos_keys - atom_ref_pos_queries
                d_norm = torch.sum(d * d, dim=-1, keepdim=True)
                d_norm = 1 / (1 + d_norm)

                atom_uid = feats["ref_space_uid"]
                atom_mask_queries = atom_mask.view(B, K, W, 1)
                atom_mask_keys = (
                    to_keys(atom_mask.unsqueeze(-1).float()).view(B, K, 1, H).bool()
                )
                atom_uid_queries = atom_uid.view(B, K, W, 1)
                atom_uid_keys = (
                    to_keys(atom_uid.unsqueeze(-1).float()).view(B, K, 1, H).long()
                )
                # Reference offsets only mean something within one reference frame.
                v = (
                    (
                        atom_mask_queries
                        & atom_mask_keys
                        & (atom_uid_queries == atom_uid_keys)
                    )
                    .float()
                    .unsqueeze(-1)
                )

                p = self.embed_atompair_ref_pos(d) * v
                p = p + self.embed_atompair_ref_dist(d_norm) * v
                p = p + self.embed_atompair_mask(v) * v

                atom_to_token = atom_to_token_membership(feats, M)
                atom_to_token_queries = atom_to_token.view(B, K, W, atom_to_token.shape[-1])
                atom_to_token_keys = to_keys(atom_to_token)
                z_to_p = self.z_to_p_trans(z)
                z_to_p = torch.einsum("bijd,bwki,bwlj->bwkld", z_to_p, atom_to_token_queries, atom_to_token_keys)
                p = p + z_to_p

                p = p + self.c_to_p_trans_q(c.view(B, K, W, 1, c.shape[-1]))
                p = p + self.c_to_p_trans_k(to_keys(c).view(B, K, 1, H, c.shape[-1]))
                p = p + self.p_mlp(p)

            if model_cache is not None:
                layer_cache["q"] = q
                layer_cache["c"] = c
                layer_cache["p"] = p
                layer_cache["to_keys"] = to_keys

        # q and c do not depend on the noisy coordinates; each of the
        # `multiplicity` samples adds its own.
        c = c.repeat_interleave(multiplicity, 0)
        atom_mask = atom_mask.repeat_interleave(multiplicity, 0)

        if self.structure_prediction:
            q = q.repeat_interleave(multiplicity, 0)
            q = q + self.r_to_q_trans(r) * atom_mask.unsqueeze(-1)
            q = self.atom_encoder(
                q=q,
                mask=atom_mask,
                c=c,
                p=p,
                multiplicity=multiplicity,
                to_keys=to_keys,
                model_cache=layer_cache,
                rope=rope,
            )

        q_to_a = self.atom_to_token_trans(q)
        atom_to_token = atom_to_token_membership(feats, M, multiplicity)
        atom_to_token_mean = atom_to_token / (
            atom_to_token.sum(dim=1, keepdim=True) + 1e-6
        )
        a = torch.bmm(atom_to_token_mean.transpose(1, 2), q_to_a)

        return a, q, c, p, to_keys


class AtomAttentionDecoder(Module):
    """Broadcast tokens to their atoms, attend within windows, read out the update."""

    def __init__(
        self,
        atom_s,
        atom_z,
        token_s,
        attn_window_queries,
        attn_window_keys,
        atom_decoder_depth,
        atom_decoder_heads,
    ):

        super().__init__()

        self.a_to_q_trans = LinearNoBias(2 * token_s, atom_s)

        self.atom_decoder = AtomTransformer(
            attn_window_queries=attn_window_queries,
            attn_window_keys=attn_window_keys,
            depth=atom_decoder_depth,
            heads=atom_decoder_heads,
            dim=atom_s,
            dim_single_cond=atom_s,
            dim_pairwise=atom_z,
        )

        self.atom_feat_to_atom_pos_update = nn.Sequential(
            nn.LayerNorm(atom_s), Float32LinearNoBias(atom_s, 3)
        )

    def forward(self, a, q, c, p, feats, to_keys, rope, multiplicity, model_cache):
        # The decoder produces coordinates, so it runs in float32 whatever the
        # caller's autocast context.
        device_type = a.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            return self._forward_fp32(
                a=a,
                q=q,
                c=c,
                p=p,
                feats=feats,
                to_keys=to_keys,
                rope=rope,
                multiplicity=multiplicity,
                model_cache=model_cache,
            )

    def _forward_fp32(
        self, a, q, c, p, feats, to_keys, rope, multiplicity, model_cache
    ):
        a = a.float()
        q = q.float()
        c = c.float()
        p = p.float()

        a_to_q = self.a_to_q_trans(a)
        atom_to_token = atom_to_token_membership(feats, a_to_q.shape[-2], multiplicity)
        q = q + torch.bmm(atom_to_token, a_to_q)

        layer_cache = None
        if model_cache is not None:
            layer_cache = model_cache.setdefault("atomdecoder", {})

        q = self.atom_decoder(
            q=q,
            mask=feats["atom_pad_mask"].repeat_interleave(multiplicity, 0),
            c=c,
            p=p,
            multiplicity=multiplicity,
            to_keys=to_keys,
            model_cache=layer_cache,
            rope=rope,
        )

        return self.atom_feat_to_atom_pos_update(q)

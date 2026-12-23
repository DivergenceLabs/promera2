# Adapted from Boltz (https://github.com/jwohlwend/boltz), MIT License; see NOTICE.
import torch
from pytorch_lightning import LightningModule
from tinyprot.feature import _ntoks
from torch import nn

from .confidence import PAEConfidenceModule
from .diffusion import AtomDiffusion
from .encoders import RelativePositionEncoder
from .esmc import ESMCPairEmbedder
from .sampler import sample_edm
from .trunk import DistogramModule, InputEmbedder, MSAModule, PairformerModule
from .utils import compute_random_augmentation


class Promera2(LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        cfg = cfg.model
        token_z = cfg.dims.token_z

        s_input_dim = cfg.dims.token_s + 2 * _ntoks + 2
        self.z_init_1 = nn.Linear(s_input_dim, token_z, bias=False)
        self.z_init_2 = nn.Linear(s_input_dim, token_z, bias=False)

        self.input_embedder = InputEmbedder(cfg.dims.atom_s, cfg.dims.token_s, cfg.dims.atom_feature_dim)
        self.rel_pos = RelativePositionEncoder(token_z)
        self.token_bonds = nn.Linear(1, token_z, bias=False)
        self.esmc_pair_embedder = ESMCPairEmbedder(pair_dim=token_z, **cfg.esmc_args)

        self.z_norm = nn.LayerNorm(token_z)
        self.z_recycle = nn.Linear(token_z, token_z, bias=False)

        self.msa_module = MSAModule(token_z=token_z, s_input_dim=s_input_dim, **cfg.msa_args)
        self.disto_embed = nn.Embedding(51, token_z)
        self.pairformer_module = PairformerModule(token_z, **cfg.pairformer_args)
        self.distogram_module = DistogramModule(token_z, cfg.num_bins)

        self.structure_module = AtomDiffusion(self.cfg.diffusion.sigma_data, **cfg.dims, **cfg.score_model_args)

        head = cfg.confidence_module_args
        self.trunk_confidence_module = PAEConfidenceModule(token_z, head, sample_conditioned=False)
        self.sm_confidence_module = PAEConfidenceModule(token_z, head, sample_conditioned=True)

    def subsample_msa(self, feats):
        """Draw msas_per_trunk_iter rows of the MSA at random; a shallower MSA is zero-padded to that depth."""
        depth = self.cfg.model.msas_per_trunk_iter
        num_selected = min(feats["msa"].shape[1], depth)

        # Only rows with at least one valid token are drawn.
        valid_rows = feats["msa_mask"].bool().any(dim=-1)
        scores = torch.rand(valid_rows.shape, device=valid_rows.device)
        scores.masked_fill_(~valid_rows, -1.0)
        indices = scores.topk(num_selected, dim=1).indices
        selected_valid = valid_rows.gather(1, indices)

        keys = ["msa", "msa_mask", "msa_paired", "deletion_value", "has_deletion"]
        if "msa_soft" in feats:  # the soft alignment of the design task
            keys.append("msa_soft")
        new = {**feats}
        for key in keys:
            value = feats[key]
            trailing = (1,) * (value.ndim - 2)
            rows = indices.reshape(*indices.shape, *trailing).expand(-1, -1, *value.shape[2:])
            valid = selected_valid.reshape(*selected_valid.shape, *trailing)
            output = value.new_zeros((value.shape[0], depth, *value.shape[2:]))
            output[:, :num_selected] = torch.where(valid, value.gather(1, rows), 0)
            new[key] = output
        return new

    def pairformer_forward(self, feats, recycling_steps):
        s_inputs = self.input_embedder(feats)

        z_init = self.z_init_1(s_inputs)[:, :, None] + self.z_init_2(s_inputs)[:, None, :]
        relative_position_encoding = self.rel_pos(feats)
        z_init = z_init + relative_position_encoding
        z_init = z_init + self.token_bonds(feats["token_bonds"].unsqueeze(-1).float())
        z_init = z_init + self.esmc_pair_embedder(feats).to(z_init.dtype)

        # Optional distance conditioning, filled by none of the packaged tasks: distogram_emb is the bin of each known
        # token-token distance (edges at 1, 2, ..., 50 A), distogram_mask marks those pairs.
        if "distogram_emb" in feats:
            z_init = z_init + torch.where(
                feats["distogram_mask"][..., None],
                self.disto_embed(feats["distogram_emb"]),
                0.0,
            )

        z = torch.zeros_like(z_init)

        mask = feats["token_pad_mask"].float()
        pair_mask = mask[:, :, None] * mask[:, None, :]

        pdistogram = []

        for i in range(recycling_steps):
            # The design task sets training mode on this module to differentiate through the last recycle.
            enable_grad = self.training and i == recycling_steps - 1
            with torch.set_grad_enabled(enable_grad):
                # Autocast caches casts of leaf tensors; one cached under no_grad carries no graph.
                if enable_grad and torch.is_autocast_enabled():
                    torch.clear_autocast_cache()

                z = z_init + self.z_recycle(self.z_norm(z))
                z = z + self.msa_module(z, s_inputs, self.subsample_msa(feats))
                z = self.pairformer_module(z, pair_mask)
                pdistogram.append(self.distogram_module(z))

        return {
            "s_inputs": s_inputs,
            "z": z,
            "relpos": relative_position_encoding,
            "pdistogram": pdistogram,
        }

    def sample_diffusion(self, batch, out, cfg):
        """Sample cfg.diffusion_samples structures in cfg.diffusion_steps steps with the sampler settings
        cfg.diffusion. sample_noisy holds the noisy coordinates of every step: (samples, steps, atoms, 3)."""
        model_cache = {}

        def denoise(coords, sigma):
            # A random rigid motion before every call of the score model.
            with torch.autocast(device_type="cuda", enabled=False):
                coords = coords.float()
                random_R, random_tr = compute_random_augmentation(coords.shape[0], device=self.device)
                coords = coords - coords.mean(dim=-2, keepdims=True)
                coords = torch.einsum("bmd,bds->bms", coords, random_R) + random_tr
            denoised = self.structure_module(
                coords, sigma, s_inputs=out["s_inputs"], z_trunk=out["z"], relative_position_encoding=out["relpos"],
                feats=batch, multiplicity=cfg.diffusion_samples, model_cache=model_cache)
            return coords, denoised

        coords, noisy = sample_edm(
            denoise, batch["atom_pad_mask"], cfg.diffusion_samples, cfg.diffusion, cfg.diffusion_steps)
        return {"sample_atom_coords": coords, "sample_noisy": torch.stack(noisy).transpose(0, 1)}

    def predict_step(self, batch, batch_idx):
        self.inference_task.run_batch(self, batch)

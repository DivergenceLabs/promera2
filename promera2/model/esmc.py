"""ESM-C sequence conditioning adapted from ESMFold2."""
# SingleToPair and ESMFold2LanguageModelShim are modified from esm/models/esmfold2/layers.py of ESM 3.4.1.post1
# (https://github.com/Biohub/esm), Copyright 2026 Biohub. All rights reserved. Licensed under the Apache License,
# Version 2.0; see NOTICE.

import torch
from torch import Tensor, nn


class SingleToPair(nn.Module):
    """Convert per-token LM features into directed pair features.

    This is the ESMFold2 construction: after a learned down-projection, each
    ordered pair receives both the elementwise product and signed difference
    of its endpoint embeddings, followed by a two-layer MLP.
    """

    def __init__(self, input_dim: int, downproject_dim: int, output_dim: int):
        super().__init__()
        self.downproject = nn.Linear(input_dim, downproject_dim)
        self.output_mlp = nn.Sequential(
            nn.Linear(2 * downproject_dim, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.downproject(x)
        pair = torch.cat(
            [
                x.unsqueeze(2) * x.unsqueeze(1),
                x.unsqueeze(2) - x.unsqueeze(1),
            ],
            dim=-1,
        )
        return self.output_mlp(pair)


class ESMFold2LanguageModelShim(nn.Module):
    """Learn an ESM-C layer mixture and map it to a pair representation."""

    def __init__(self, pair_dim: int, lm_dim: int, num_layers: int):
        super().__init__()
        self.num_hidden_states = num_layers + 1
        self.base_z_mlp = nn.Sequential(
            SingleToPair(pair_dim, pair_dim, pair_dim),
            nn.LayerNorm(pair_dim),
        )
        self.base_z_linear = nn.Sequential(
            nn.LayerNorm(lm_dim),
            nn.Linear(lm_dim, pair_dim, bias=False),
        )
        # A zero vector produces ESMFold2's initial uniform layer mixture.
        self.base_z_combine = nn.Parameter(torch.zeros(self.num_hidden_states))

    def forward(self, hidden_states: Tensor) -> Tensor:
        # hidden_states: [B, L, layers + 1, lm_dim]
        lm_z = self.base_z_linear(hidden_states)
        weights = self.base_z_combine.softmax(dim=0)
        lm_z = torch.einsum("l,btld->btd", weights, lm_z)
        return self.base_z_mlp(lm_z)


class ESMCPairEmbedder(nn.Module):
    """Run the frozen ESM-C backbone on full chains and emit pair features for the cropped tokens.

    ESM-C is loaded on first use and kept outside the registered module tree:
    it is not part of the promera2 weight files, and several models can share one copy.
    The ESMFold2 shim remains a normal submodule, so its weights are in the weight files.
    """

    def __init__(self, *, pair_dim: int, model_name: str, lm_dim: int, num_layers: int):
        super().__init__()
        self.model_name = model_name
        self.lm_dim = int(lm_dim)
        self.num_layers = int(num_layers)
        self.language_model = ESMFold2LanguageModelShim(
            pair_dim=pair_dim,
            lm_dim=self.lm_dim,
            num_layers=self.num_layers,
        )
        # Bypass nn.Module.__setattr__ so that ESM-C stays out of the state dict.
        object.__setattr__(self, "_esmc_model", None)

    def _load_esmc(self, device: torch.device) -> nn.Module:
        model = self._esmc_model
        if model is None:
            from esm.models.esmc import EsmcModel

            model = EsmcModel.from_pretrained(self.model_name, device=device, dtype=torch.bfloat16)
            model.eval()
            model.requires_grad_(False)
            object.__setattr__(self, "_esmc_model", model)
        else:
            model_device = next(model.parameters()).device
            if model_device != device:
                model.to(device=device, dtype=torch.bfloat16)
        model.eval()
        return model

    def share_esmc(self, other: "ESMCPairEmbedder", device: torch.device) -> None:
        """Use the ESM-C of another embedder instead of loading a second copy."""
        object.__setattr__(self, "_esmc_model", other._load_esmc(device))

    def _stream_cropped_hidden_states(self, model, input_ids, sequence_id, mapping):
        """Retain crop positions at each layer, while encoding full sequences.

        Native ESM-C collects pre-block inputs and the final normalized output.
        Hooks gather those exact states before the full-length tensors are freed,
        avoiding both the retained full-length layer list and its stacked copy.
        """
        states = []
        indices = mapping.clamp_min(0)[..., None].expand(-1, -1, self.lm_dim)

        def collect(state):
            states.append(state.gather(1, indices).masked_fill(
                (mapping < 0)[..., None], 0))

        handles = []
        try:
            for block in model.transformer.blocks:
                handles.append(block.register_forward_pre_hook(
                    lambda _module, args: collect(args[0])))
            handles.append(model.transformer.norm.register_forward_hook(
                lambda _module, _args, output: collect(output)))
            model(input_ids=input_ids, sequence_id=sequence_id,
                  output_hidden_states=False, compute_sae=False, return_dict=True)
            if len(states) != self.num_layers + 1:
                raise RuntimeError(f"Expected {self.num_layers + 1} ESM-C states, got {len(states)}")
            return torch.stack(states, dim=2)
        finally:
            for handle in handles:
                handle.remove()

    def _gather_cropped_hidden_states(self, model, input_ids, sequence_id, crop_to_input):
        # ESM-C returns [layers + 1, B, L, D].
        hidden_states = model(
            input_ids=input_ids,
            sequence_id=sequence_id,
            output_hidden_states=True,
            return_dict=True,
        ).hidden_states.permute(1, 2, 0, 3)
        safe_indices = crop_to_input.clamp_min(0)
        gather_indices = safe_indices[..., None, None].expand(
            -1,
            -1,
            hidden_states.shape[-2],
            hidden_states.shape[-1],
        )
        cropped = hidden_states.gather(1, gather_indices)
        return cropped.masked_fill((crop_to_input < 0)[..., None, None], 0)

    def compute_cropped_hidden_states(self, feats: dict[str, Tensor]) -> Tensor:
        """ESM-C states of every layer at the token positions: [B, N, layers + 1, lm_dim]."""
        input_ids = feats["esmc_input_ids"].long()
        sequence_id = feats["esmc_sequence_id"].long()
        crop_to_input = feats["esmc_crop_to_input"].long()
        model = self._load_esmc(input_ids.device)

        with torch.inference_mode():
            # The streaming hooks see every layer only on the eager attention path of native ESM-C.
            if type(model).__module__ == "esm.models.esmc.model" and not model._use_flash_attn:
                cropped = self._stream_cropped_hidden_states(
                    model, input_ids, sequence_id, crop_to_input)
            else:
                cropped = self._gather_cropped_hidden_states(
                    model, input_ids, sequence_id, crop_to_input)

        # Inference tensors cannot enter autograd; the clone is an ordinary tensor.
        return cropped.clone()

    def forward(self, feats: dict[str, Tensor]) -> Tensor:
        return self.language_model(self.compute_cropped_hidden_states(feats))

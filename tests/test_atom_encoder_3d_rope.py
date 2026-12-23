import math

import torch

from promera2.model.diffusion import DiffusionModule, mean_noisy_positions_by_token
from promera2.model.layers.attention import (
    apply_atom_3d_rope,
    build_atom_3d_rope,
    center_3d_rope_positions,
)
from tinyprot.feature import _ntoks


def test_preconditioned_coordinate_frequency_bands():
    # Use a small probe displacement so atan2 does not wrap the high-frequency
    # phase into its principal interval.
    probe_displacement = 0.01
    positions = torch.tensor([[[probe_displacement, 0.0, 0.0]]])
    cos, sin = build_atom_3d_rope(
        positions,
        head_dim=36,
        spatial_pairs_per_axis=6,
        spatial_base_frequency=100.0,
        spatial_frequency_scale=32 * math.pi,
    )
    frequencies = torch.atan2(sin, cos) / probe_displacement

    expected = 32 * math.pi * 100.0 ** (-torch.arange(6) / 6)
    torch.testing.assert_close(frequencies[0, 0, :6], expected)
    assert cos.dtype == torch.float32
    assert sin.dtype == torch.float32


def test_token_frequency_bands_span_contact_to_complex_scales():
    positions = torch.tensor([[[1.0, 0.0, 0.0]]])
    cos, sin = build_atom_3d_rope(
        positions,
        head_dim=48,
        spatial_pairs_per_axis=8,
        spatial_base_frequency=625.0,
        spatial_frequency_scale=8 * math.pi,
    )
    phases = torch.atan2(sin, cos)
    expected = 8 * math.pi * 625.0 ** (-torch.arange(8) / 8)
    # The first phase wraps at a unit displacement, so compare the wrapped phases.
    expected_phases = torch.atan2(expected.sin(), expected.cos())
    torch.testing.assert_close(phases[0, 0, :8], expected_phases)
    assert phases.shape[-1] == 24


def test_rotary_attention_scores_are_translation_invariant():
    torch.manual_seed(0)
    positions = torch.randn(2, 7, 3)
    query = torch.randn(2, 7, 3, 36)
    key = torch.randn(2, 7, 3, 36)
    # This is several times larger than the configured 1 A augmentation after
    # low-noise preconditioning, without manufacturing catastrophic FP32
    # cancellation by adding an enormous absolute offset.
    shift = torch.tensor([[[0.25, -0.125, 0.0625]]])
    mask = torch.ones(positions.shape[:2], dtype=torch.bool)

    cos, sin = build_atom_3d_rope(
        center_3d_rope_positions(positions, mask),
        head_dim=36,
        spatial_pairs_per_axis=6,
        spatial_base_frequency=100.0,
        spatial_frequency_scale=32 * math.pi,
    )
    shifted_cos, shifted_sin = build_atom_3d_rope(
        center_3d_rope_positions(positions + shift, mask),
        head_dim=36,
        spatial_pairs_per_axis=6,
        spatial_base_frequency=100.0,
        spatial_frequency_scale=32 * math.pi,
    )
    scores = torch.einsum(
        "bihd,bjhd->bhij",
        apply_atom_3d_rope(query, cos, sin),
        apply_atom_3d_rope(key, cos, sin),
    )
    shifted_scores = torch.einsum(
        "bihd,bjhd->bhij",
        apply_atom_3d_rope(query, shifted_cos, shifted_sin),
        apply_atom_3d_rope(key, shifted_cos, shifted_sin),
    )
    torch.testing.assert_close(scores, shifted_scores, atol=2e-4, rtol=2e-4)


def test_highest_band_resolves_signed_quarter_angstrom_displacements():
    # At low noise c_in ~= 1 / sigma_data, so +/-0.25 A becomes +/-0.015625 in
    # the normalized coordinate system. Choose Q/K components that isolate
    # the sine cross-term of the highest-frequency x-axis rotary pair.
    sigma_data = 16.0
    displacement = 0.25 / sigma_data
    origins = torch.zeros(1, 1, 3)
    positive = origins.clone()
    negative = origins.clone()
    positive[..., 0] = displacement
    negative[..., 0] = -displacement

    query = torch.zeros(1, 1, 1, 36)
    key = torch.zeros_like(query)
    query[..., 0] = 1.0
    key[..., 18] = 1.0
    q_cos, q_sin = build_atom_3d_rope(
        origins,
        head_dim=36,
        spatial_pairs_per_axis=6,
        spatial_base_frequency=100.0,
        spatial_frequency_scale=32 * math.pi,
    )
    p_cos, p_sin = build_atom_3d_rope(
        positive,
        head_dim=36,
        spatial_pairs_per_axis=6,
        spatial_base_frequency=100.0,
        spatial_frequency_scale=32 * math.pi,
    )
    n_cos, n_sin = build_atom_3d_rope(
        negative,
        head_dim=36,
        spatial_pairs_per_axis=6,
        spatial_base_frequency=100.0,
        spatial_frequency_scale=32 * math.pi,
    )

    rotated_query = apply_atom_3d_rope(query, q_cos, q_sin)
    positive_score = (rotated_query * apply_atom_3d_rope(key, p_cos, p_sin)).sum()
    negative_score = (rotated_query * apply_atom_3d_rope(key, n_cos, n_sin)).sum()

    torch.testing.assert_close(positive_score, -negative_score)
    torch.testing.assert_close(
        (positive_score - negative_score).abs(),
        torch.tensor(2 * math.sin(32 * math.pi * displacement)),
    )


ATOMS, TOKENS, SAMPLES = 8, 4, 2
PADDED_ATOMS = [6, 7]  # together they fill the last attention window


def _diffusion_module():
    torch.manual_seed(0)
    module = DiffusionModule(
        token_s=24,
        token_z=8,
        atom_s=144,
        atom_z=16,
        atoms_per_window_queries=2,
        atoms_per_window_keys=4,
        atom_feature_dim=389,
        dim_fourier=8,
        atom_encoder_depth=1,
        atom_encoder_heads=4,
        token_transformer_depth=1,
        token_transformer_heads=1,
        atom_decoder_depth=1,
        atom_decoder_heads=4,
        conditioning_transition_layers=1,
        atom_rope_spatial_pairs_per_axis=6,
        atom_rope_spatial_base_frequency=100.0,
        atom_rope_spatial_frequency_scale=32 * math.pi,
        token_rope_spatial_pairs_per_axis=8,
        token_rope_spatial_base_frequency=625.0,
        token_rope_spatial_frequency_scale=8 * math.pi,
    )
    # Several output projections start at zero; give them values so that the
    # output depends on every input.
    with torch.no_grad():
        for parameter in module.parameters():
            if not parameter.any():
                parameter.normal_(std=0.1)
    return module


def _inputs():
    atom_pad_mask = torch.ones(1, ATOMS, dtype=torch.bool)
    atom_pad_mask[0, PADDED_ATOMS] = False
    feats = {
        "ref_pos": torch.randn(1, ATOMS, 3),
        "ref_charge": torch.randn(1, ATOMS),
        "atom_pad_mask": atom_pad_mask,
        "ref_element": torch.randint(0, 128, (1, ATOMS)),
        "ref_atom_name_chars": torch.randint(0, 64, (1, ATOMS, 4)),
        "atom_is_std": torch.ones(1, ATOMS, dtype=torch.bool),
        "ref_hydrogens": torch.randint(0, 8, (1, ATOMS)),
        "ref_space_uid": torch.tensor([[0, 0, 1, 1, 2, 2, 0, 0]]),
        "atom_to_token": torch.tensor([[0, 0, 1, 1, 2, 2, 0, 0]]),
        "restype": torch.zeros(1, TOKENS, dtype=torch.long),
        "token_pad_mask": torch.ones(1, TOKENS, dtype=torch.bool),
    }
    return dict(
        s_inputs=torch.randn(1, TOKENS, 24 + 2 * _ntoks + 2),
        z_trunk=torch.randn(1, TOKENS, TOKENS, 8),
        r_noisy=torch.randn(SAMPLES, ATOMS, 3),
        times=torch.randn(SAMPLES),
        relative_position_encoding=torch.randn(1, TOKENS, TOKENS, 8),
        feats=feats,
        multiplicity=SAMPLES,
    )


def test_token_centroids_ignore_padded_atoms():
    feats = {
        "atom_to_token": torch.tensor([[0, 0, 1, 1]]),
        "atom_pad_mask": torch.tensor([[1, 1, 1, 0]], dtype=torch.bool),
        "token_pad_mask": torch.tensor([[1, 1, 1]], dtype=torch.bool),
    }
    coords = torch.tensor(
        [[[2.0, 0.0, 0.0], [100.0, 0.0, 0.0], [6.0, 0.0, 0.0], [999.0, 0.0, 0.0]]]
    )
    positions, valid = mean_noisy_positions_by_token(coords, feats, multiplicity=1)

    # Token 1 averages its one real atom; token 2 has no atoms at all.
    torch.testing.assert_close(positions[0, :, 0], torch.tensor([51.0, 6.0, 0.0]))
    torch.testing.assert_close(valid, torch.tensor([[True, True, False]]))


def test_coordinates_of_padded_atoms_do_not_reach_real_atoms():
    module = _diffusion_module().eval()
    inputs = _inputs()
    real = [i for i in range(ATOMS) if i not in PADDED_ATOMS]
    moved = dict(inputs, r_noisy=inputs["r_noisy"].clone())
    moved["r_noisy"][:, PADDED_ATOMS] += torch.tensor([100.0, -50.0, 25.0])
    with torch.no_grad():
        first = module(**inputs)
        second = module(**moved)
        moved["r_noisy"][:, real[0]] += 1.0
        third = module(**moved)
    torch.testing.assert_close(first[:, real], second[:, real], rtol=0, atol=0)
    assert not torch.allclose(second[:, real], third[:, real])


def test_each_diffusion_sample_equals_a_call_of_its_own():
    module = _diffusion_module().eval()
    inputs = _inputs()
    with torch.no_grad():
        together = module(**inputs)
        for sample in range(SAMPLES):
            one = slice(sample, sample + 1)
            alone = module(**dict(inputs, r_noisy=inputs["r_noisy"][one], times=inputs["times"][one], multiplicity=1))
            torch.testing.assert_close(together[one], alone, rtol=1e-4, atol=1e-5)


def test_cached_conditioning_matches_recomputation():
    module = _diffusion_module().eval()
    inputs = _inputs()
    later = dict(
        inputs, r_noisy=torch.randn(SAMPLES, ATOMS, 3), times=torch.randn(SAMPLES)
    )
    cache = {}
    with torch.no_grad():
        module(**inputs, model_cache=cache)
        cached = module(**later, model_cache=cache)
        recomputed = module(**later)
    torch.testing.assert_close(cached, recomputed, rtol=0, atol=0)

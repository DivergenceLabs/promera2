"""promera2 diffusion mirror check regression tests."""
import unittest
from promera2.utils import mirror_check as MODULE


class AuthoritativeCallTests(unittest.TestCase):
    @staticmethod
    def row(handedness: str, jaccard: float, nll: float | str = "") -> dict:
        return {
            "design_name": "d1",
            "hero": "h1",
            "sample_handedness": handedness,
            "sample_trunk_contact_jaccard": jaccard,
            "distogram_nll_nats_per_pair": nll,
        }

    def test_one_mirror_rejects_even_when_normal_samples_agree_better(self):
        rows = [self.row("normal", .99, .1)] * 4 + [self.row("flipped", .01, 10.)]
        result = MODULE.classify_hero_group(rows)
        self.assertEqual(result["sample_call"], "flipped")
        self.assertEqual(result["flipped_samples"], 1)
        self.assertEqual(result["evidence_category"], "any_reflected_sample")

    def test_all_normal_samples_pass(self):
        result = MODULE.classify_hero_group([self.row("normal", .1)] * 5)
        self.assertEqual(result["sample_call"], "normal")

    def test_unresolved_or_missing_samples_do_not_pass(self):
        for rows in ([], [self.row("unresolved", .5)], [self.row("normal", .9), self.row("unresolved", .1)]):
            self.assertEqual(MODULE.classify_hero_group(rows)["sample_call"], "unresolved")

    def test_any_mirror_critic_rejects_candidate(self):
        result = MODULE.classify_design_group([
            {"design_name": "d1", "sample_call": call} for call in ("normal", "normal", "flipped", "normal")])
        self.assertEqual(result["design_call"], "flipped")
        self.assertFalse(result["all_critics_normal"])


if __name__ == "__main__":
    unittest.main()


def test_diffusion_preflight_does_not_need_references():
    from omegaconf import OmegaConf
    MODULE.validate_references(OmegaConf.create({"scoring": {"mirror_filter": {"policy": "diffusion"}}}))


def test_uncheckable_vhh_is_unresolved_without_reference():
    from omegaconf import OmegaConf
    from tinyprot.structure import Structure
    struct = Structure.from_schema({"B": {"type": "protein", "sequence": "ACDE"}})
    rows = MODULE.authoritative_samples([struct], OmegaConf.create({"scoring": {"seed": 42}}), "B")
    assert rows[0]["binder_phi"] is None
    assert rows[0]["sample_handedness"] == "unresolved"
    assert rows[0]["seed"] == 42
    assert not any("rmsd" in key or "aligned_ca" in key for key in rows[0])
    assert MODULE.authoritative_summary(rows, "critic")["sample_call"] == "unresolved"

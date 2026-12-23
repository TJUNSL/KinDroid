"""Check that each paired control changes only the intended training settings."""
import unittest

import main


class PairedSettings(unittest.TestCase):
    def configurations(self, dataset, extra):
        parser = main.setup_parser()
        options = parser.parse_args(["--dataset", dataset, "--seed", "1993", "1994", "1995"] + extra)
        return main.plan(options)[1]

    def test_controls(self):
        changes = {
            "prev_targets": {"teacher_mode": "prev_segmented"},
            "fixed_weight": {"lambda_mode": "fixed"},
            "prev_ranking": {"gap_strategy": "previous_matched"},
            "random_pairs": {"gap_selection": "random"},
            "aug_noise": {"engine_profile": "augmentation", "noise_gray": 2},
            "aug_balanced": {"engine_profile": "augmentation", "noise_gray": 0,
                             "oversample": "group_balanced"},
            "aug_both": {"engine_profile": "augmentation", "noise_gray": 2,
                         "oversample": "group_balanced"},
        }
        for dataset in ("amd", "vs", "years"):
            defaults = self.configurations(dataset, [])
            self.assertEqual([c["seed"] for c in defaults], [[1993], [1994], [1995]])
            for cfg in defaults:
                self.assertEqual(cfg["oversample"], "source_last")
                self.assertEqual(cfg["gap_strategy"], "dual")
                self.assertEqual(cfg["gap_mode"], "new_only")
                self.assertNotIn("noise_gray", cfg)
            for arm, delta in changes.items():
                with self.subTest(dataset=dataset, control=arm):
                    actual = self.configurations(dataset, ["--control", arm])
                    expected = []
                    for base in defaults:
                        name = f"{dataset}_{arm}_s{base['seed'][0]}"
                        expected.append(dict(base, prefix=name, run_id=name, ablation_arm=arm, **delta))
                    self.assertEqual(actual, expected)

    def test_replay_cannot_select_a_kindroid_control(self):
        opts = main.setup_parser().parse_args(["--config", str(main.ROOT / "exps" / "replay.json"),
                                                "--control", "aug_both"])
        with self.assertRaisesRegex(ValueError, "kindroid"):
            main.plan(opts)

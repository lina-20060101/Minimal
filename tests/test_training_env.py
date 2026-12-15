import unittest

from autodl_starter.training_env import plan


class TrainingEnvironmentTest(unittest.TestCase):
    def test_autodl_torch_230_uses_matched_isolated_stack(self):
        old = {"torch": "2.3.0+cu121", "torchvision": "0.18.0+cu121",
               "torchaudio": "2.3.0+cu121"}
        folder, requirements = plan(old)
        self.assertEqual(folder, "qlora-torch271-env")
        self.assertEqual(requirements, {
            "torch": "2.7.1", "torchvision": "0.22.1", "torchaudio": "2.7.1"})
        self.assertEqual(old["torch"], "2.3.0+cu121")

    def test_supported_torch_versions_preserve_image(self):
        for ver in ("2.4.0+cu121", "2.7.0+cu128", "2.10.0+cu130"):
            installed = {"torch": ver}
            self.assertEqual(plan(installed), ("qlora-env", installed))

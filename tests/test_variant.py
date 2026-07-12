import unittest
from pathlib import Path

from PIL import Image

import variant_config


ROOT = Path(__file__).resolve().parents[1]


class MaidKirieVariantTests(unittest.TestCase):
    def test_variant_configuration(self):
        self.assertFalse(variant_config.ENABLE_QWEN)
        self.assertEqual(variant_config.ENABLED_CHARACTERS, ("maid-kirie",))

    def test_v2_maid_atlas(self):
        with Image.open(ROOT / "assets" / "maid-kirie.webp") as image:
            self.assertEqual(image.size, (1536, 2288))


if __name__ == "__main__":
    unittest.main()

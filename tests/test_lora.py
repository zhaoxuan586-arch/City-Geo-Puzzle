"""Offline train/save/reload tests; no pretrained weight downloads."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.train_chinese_clip_lora import (
    augment_geometry_image,
    find_attention_projections,
    main,
    open_rgb,
    pair_batches,
    scale_lora_state_dict,
)


class PairBatchTest(unittest.TestCase):
    def test_never_creates_a_singleton_or_exceeds_batch_limit(self):
        for size in range(2, 16):
            for limit in range(2, 9):
                with self.subTest(size=size, limit=limit):
                    batches = pair_batches(list(range(size)), limit)
                    self.assertTrue(all(2 <= len(batch) <= limit for batch in batches))
                    self.assertEqual(
                        len({item for batch in batches for item in batch}),
                        size - int(limit == 2 and size % 2 == 1),
                    )

    @unittest.skipUnless(importlib.util.find_spec("PIL") is not None, "Pillow required")
    def test_geometry_augmentation_preserves_size_and_rgb(self):
        import random
        from PIL import Image

        img = Image.new("RGB", (64, 48), (120, 140, 160))
        rng = random.Random(7)
        for _ in range(10):
            out = augment_geometry_image(img, rng)
            self.assertEqual(out.mode, "RGB")
            self.assertEqual(out.size, (64, 48))

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch required")
    def test_wise_ft_scales_only_lora_b(self):
        import torch

        state = {
            "base.q_proj.lora_A.default.weight": torch.ones(2, 4),
            "base.q_proj.lora_B.default.weight": torch.ones(4, 2) * 2.0,
        }
        scaled = scale_lora_state_dict(state, 0.5)
        self.assertTrue(torch.allclose(scaled["base.q_proj.lora_A.default.weight"], torch.ones(2, 4)))
        self.assertTrue(torch.allclose(scaled["base.q_proj.lora_B.default.weight"], torch.ones(4, 2)))


@unittest.skipUnless(
    all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers", "peft", "PIL")),
    "torch, transformers, peft and Pillow are required for the optional LoRA test",
)
class TinyChineseCLIPTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PIL import Image, ImageDraw
        import torch
        from transformers import (
            BertTokenizerFast,
            ChineseCLIPConfig,
            ChineseCLIPImageProcessor,
            ChineseCLIPModel,
            ChineseCLIPProcessor,
            ChineseCLIPTextConfig,
            ChineseCLIPVisionConfig,
        )

        work = TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.root = root = Path(work.name)
        cls.base = root / "tiny-base"
        cls.manifest = root / "pairs.jsonl"
        cls.records = []
        cls.words = list("一二三四五")
        vocab = root / "vocab.txt"
        vocab.write_text(
            "\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *cls.words]) + "\n",
            encoding="utf-8",
        )
        cls.processor = ChineseCLIPProcessor(
            tokenizer=BertTokenizerFast(vocab_file=str(vocab)),
            image_processor=ChineseCLIPImageProcessor(
                size={"height": 32, "width": 32},
                crop_size={"height": 32, "width": 32},
            ),
        )
        text_config = ChineseCLIPTextConfig(
            vocab_size=10, hidden_size=24, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=4, max_position_embeddings=32,
        )
        vision_config = ChineseCLIPVisionConfig(
            hidden_size=24, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=4, image_size=32, patch_size=8,
        )
        config = ChineseCLIPConfig(
            text_config=text_config.to_dict(), vision_config=vision_config.to_dict(), projection_dim=16,
        )
        torch.manual_seed(1234)
        model = ChineseCLIPModel(config)
        cls.targets = set(find_attention_projections(model))
        model.save_pretrained(cls.base)
        cls.processor.save_pretrained(cls.base)
        for i, word in enumerate(cls.words):
            picture = root / f"image-{i}.png"
            image = Image.new("RGB", (32, 32), (i * 41, 61, 100 - i * 17))
            ImageDraw.Draw(image).line((i * 3, 0, 31 - i * 5, 31), fill=(250, 250, 50), width=2)
            image.save(picture)
            cls.records.append({"image": picture.name, "text": word})
        cls.manifest.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in cls.records),
            encoding="utf-8",
        )

    def _train_and_reload(self, device):
        import torch
        from peft import PeftModel
        from transformers import ChineseCLIPModel

        out = self.root / f"adapter-{device}"
        self.assertEqual(len(self.targets), 6)
        self.assertEqual(main(["--pairs", str(self.manifest), "--check-data"]), 0)
        with patch("src.vision_models.CHINESE_CLIP_ID", str(self.base)):
            result = main([
                "--pairs", str(self.manifest), "--output-dir", str(out),
                "--device", device, "--batch-size", "3", "--gradient-accumulation-steps", "2",
                "--epochs", "1", "--local-files-only",
            ])
        self.assertEqual(result, 0)
        self.assertTrue((out / "adapter_model.safetensors").is_file())
        config = json.loads((out / "adapter_config.json").read_text())
        self.assertEqual(set(config["target_modules"]), self.targets)
        stats = json.loads((out / "training_metadata.json").read_text())
        self.assertEqual(stats["optimizer_steps"], 1)

        sample = self.processor(
            images=[open_rgb(self.root / row["image"]) for row in self.records],
            text=self.words, padding=True, return_tensors="pt",
        )
        fresh = ChineseCLIPModel.from_pretrained(self.base, local_files_only=True).eval()
        with torch.no_grad():
            original = fresh(**sample).logits_per_image.clone()
            adapter = PeftModel.from_pretrained(fresh, out, local_files_only=True).eval()
            adapted = adapter(**sample).logits_per_image
        self.assertTrue(torch.isfinite(adapted).all())
        self.assertFalse(torch.allclose(original, adapted))

    def test_cpu_train_and_reload(self):
        self._train_and_reload("cpu")

    def test_mps_train_and_cpu_reload(self):
        import torch

        if not torch.backends.mps.is_available():
            self.skipTest("MPS not available on this host")
        self._train_and_reload("mps")


if __name__ == "__main__":
    unittest.main()

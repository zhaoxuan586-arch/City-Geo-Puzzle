"""Offline contract tests using tiny, randomly initialized HF checkpoints."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src import vision_models as vm
from src.device_utils import choose_device, inference_dtype

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_HF = HAS_TORCH and all(
    importlib.util.find_spec(package) is not None for package in ("transformers", "peft")
)


def frame() -> np.ndarray:
    image = np.zeros((84, 154, 3), np.uint8)
    cv2.rectangle(image, (25, 10), (90, 71), (255, 255, 255), 2)
    return image


@unittest.skipUnless(HAS_TORCH, "optional torch not installed")
class DeviceAndLineContract(unittest.TestCase):
    def test_cpu_and_invalid_devices(self):
        import torch

        self.assertEqual(choose_device("cpu").type, "cpu")
        self.assertIs(inference_dtype("cpu"), torch.float32)
        self.assertIs(inference_dtype("mps"), torch.float32)
        self.assertIs(inference_dtype("cuda"), torch.float16)
        for name in ("xyz", "cpu:1", "mps:1", "meta", "cuda:999"):
            with self.subTest(device=name), self.assertRaises(ValueError):
                choose_device(name)

    def test_neural_preference_and_decoder_failure(self):
        calls = []

        class FakeMLSD:
            @classmethod
            def from_pretrained(cls, model_id, local_files_only=False):
                calls.append((model_id, local_files_only))
                return cls()

            def to(self, device):
                self.model = object()
                return self

        def fake_decoder(image, model, shape, score, length):
            self.assertEqual(image.shape, (84, 154, 3))
            self.assertTrue(all(dim % 64 == 0 for dim in shape))
            return np.array([[-1, 20, 156, 20]], dtype=float)

        aux = types.ModuleType("controlnet_aux")
        aux.MLSDdetector = FakeMLSD
        decoder = types.ModuleType("controlnet_aux.mlsd.utils")
        decoder.pred_lines = fake_decoder
        engine = vm.VisionModels("cpu", local_files_only=True)
        with patch.dict(sys.modules, {"controlnet_aux": aux, "controlnet_aux.mlsd.utils": decoder}):
            self.assertEqual(engine.detect_lines(frame()), ([(0.0, 20.0, 153.0, 20.0)], "mlsd"))
            self.assertEqual(calls, [("lllyasviel/Annotators", True)])
            with patch.object(decoder, "pred_lines", side_effect=RuntimeError("fixture decoder error")):
                lines, backend = engine.detect_lines(frame())
            self.assertEqual(backend, "opencv_lsd")
            self.assertGreater(len(lines), 0)
            self.assertIn("fixture decoder error", engine.last_line_error)

        low_mem_engine = vm.VisionModels("cpu", local_files_only=True, low_memory=True)
        with patch.dict(sys.modules, {"controlnet_aux": aux, "controlnet_aux.mlsd.utils": decoder}):
            lines, backend = low_mem_engine.detect_lines(frame())
            self.assertEqual(backend, "mlsd")
            self.assertEqual(low_mem_engine.loaded_models, ())


@unittest.skipUnless(HAS_HF, "optional model dependencies not installed")
class ModelContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import (
            BertTokenizer, BitImageProcessor, ChineseCLIPConfig, ChineseCLIPImageProcessor,
            ChineseCLIPModel, ChineseCLIPProcessor, ChineseCLIPTextConfig, ChineseCLIPVisionConfig,
            DepthAnythingConfig, DepthAnythingForDepthEstimation, Dinov2Config, Dinov2Model,
            DPTImageProcessor,
        )

        tmp = tempfile.TemporaryDirectory(prefix="city-geo-model-test-")
        cls.addClassCleanup(tmp.cleanup)
        cls.root = root = Path(tmp.name)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(41)
            backbone = Dinov2Config(
                image_size=56, patch_size=14, hidden_size=24, num_attention_heads=3,
                num_hidden_layers=4, intermediate_size=48, out_indices=[1, 2, 3, 4],
                reshape_hidden_states=False,
            )
            Dinov2Model(backbone).save_pretrained(root / "dino")
            BitImageProcessor(do_resize=True, do_center_crop=True).save_pretrained(root / "dino")
            depth_cfg = DepthAnythingConfig(
                backbone_config=backbone, patch_size=14, reassemble_hidden_size=24,
                neck_hidden_sizes=[8, 12, 16, 24], fusion_hidden_size=16,
            )
            DepthAnythingForDepthEstimation(depth_cfg).save_pretrained(root / "depth")
            DPTImageProcessor(
                size={"height": 56, "width": 56}, ensure_multiple_of=14, keep_aspect_ratio=False
            ).save_pretrained(root / "depth")
            clip_cfg = ChineseCLIPConfig(
                text_config=ChineseCLIPTextConfig(
                    vocab_size=12, hidden_size=24, intermediate_size=48, num_attention_heads=3,
                    num_hidden_layers=2, max_position_embeddings=32,
                ).to_dict(),
                vision_config=ChineseCLIPVisionConfig(
                    hidden_size=24, intermediate_size=48, num_attention_heads=3, num_hidden_layers=2,
                    image_size=28, patch_size=14,
                ).to_dict(),
                projection_dim=16,
            )
            ChineseCLIPModel(clip_cfg).save_pretrained(root / "clip")
            vocab = root / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n方\n形\n圆\n窗\n线\n点\n面\n", encoding="utf-8")
            processor = ChineseCLIPProcessor(
                image_processor=ChineseCLIPImageProcessor(
                    size={"height": 28, "width": 28}, crop_size={"height": 28, "width": 28}
                ),
                tokenizer=BertTokenizer(vocab_file=str(vocab)),
            )
            processor.save_pretrained(root / "clip")
            clip = ChineseCLIPModel.from_pretrained(root / "clip", local_files_only=True)
            adapter = get_peft_model(clip, LoraConfig(r=2, lora_alpha=4, target_modules=["query", "q_proj"]))
            # Nonzero LoRA weights make this a stronger reload/routing check.
            with torch.no_grad():
                for name, parameter in adapter.named_parameters():
                    if ".lora_B." in name:
                        parameter.normal_(mean=0.0, std=0.15)
            adapter.save_pretrained(root / "lora")

    def _run_backend(self, device):
        image = frame()
        with patch.multiple(
            vm,
            DINO_MODEL_ID=str(self.root / "dino"),
            DEPTH_MODEL_ID=str(self.root / "depth"),
            CHINESE_CLIP_ID=str(self.root / "clip"),
        ):
            models = vm.VisionModels(device, self.root / "lora", local_files_only=True)
            dino = models.dinov2_patch_grid(image)
            self.assertEqual(dino.shape, (6, 11, 24))
            self.assertEqual(dino.dtype, np.float32)
            self.assertTrue(np.isfinite(dino).all())
            models.release()

            depth = models.estimate_depth(image)
            self.assertEqual(depth.shape, image.shape[:2])
            self.assertEqual(depth.dtype, np.float32)
            self.assertTrue(np.isfinite(depth).all())
            self.assertGreaterEqual(depth.min(), 0.0)
            self.assertLessEqual(depth.max(), 1.0)
            models.release()

            prompts = {"grid": ["方形", "窗"], "circle": "圆"}
            winner, scores = models.classify(image, prompts)
            self.assertIn(winner, scores)
            self.assertEqual(scores.keys(), prompts.keys())
            self.assertAlmostEqual(sum(scores.values()), 1.0, places=6)
            lora_img_emb = models.encode_image(image)
            lora_txt_emb = models.encode_texts(["方形", "圆"])
            self.assertEqual(lora_img_emb.shape, (16,))
            self.assertEqual(lora_txt_emb.shape, (2, 16))
            self.assertTrue(np.isfinite(lora_img_emb).all())
            self.assertTrue(np.isfinite(lora_txt_emb).all())
            models.release_clip()
            plain = vm.VisionModels(device, local_files_only=True)
            _, plain_scores = plain.classify(image, prompts)
            plain_img_emb = plain.encode_image(image)
            plain_txt_emb = plain.encode_texts(["方形", "圆"])
            self.assertFalse(np.allclose(list(plain_scores.values()), list(scores.values())))
            self.assertFalse(np.allclose(plain_img_emb, lora_img_emb))
            self.assertFalse(np.allclose(plain_txt_emb, lora_txt_emb))
            plain.release()

    def test_cpu(self):
        self._run_backend("cpu")

    def test_mps_when_available(self):
        import torch

        if not torch.backends.mps.is_available():
            self.skipTest("MPS is not available on this host")
        self._run_backend("mps")


if __name__ == "__main__":
    unittest.main()

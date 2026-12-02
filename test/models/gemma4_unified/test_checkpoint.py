"""Test checkpoint names without importing the native extension."""

import runpy
import unittest
from pathlib import Path

_checkpoint = runpy.run_path(
    str(
        Path(__file__).resolve().parents[3]
        / "python/infinilm/_gemma4_unified_checkpoint.py"
    )
)
remap_weights = _checkpoint["remap_weights"]
validate_keys = _checkpoint["validate_keys"]
EMBED_TOKENS = _checkpoint["EMBED_TOKENS"]
LM_HEAD = _checkpoint["LM_HEAD"]

PUBLISHED_VISION = "model.vision_embedder.patch_ln1.weight"
NATIVE_VISION = "model.embed_vision.patch_ln1.weight"
PUBLISHED_PROJECTION = "model.embed_vision.embedding_projection.weight"
NATIVE_PROJECTION = "model.embed_vision.multimodal_embedder.embedding_projection.weight"


class Gemma4UnifiedCheckpointTest(unittest.TestCase):
    def test_preserve_weight_owners_while_mapping_published_names(self):
        patch, projection, embedding = object(), object(), object()
        self.assertEqual(
            remap_weights(
                {
                    PUBLISHED_VISION: patch,
                    PUBLISHED_PROJECTION: projection,
                    EMBED_TOKENS: embedding,
                }
            ),
            {
                NATIVE_VISION: patch,
                NATIVE_PROJECTION: projection,
                EMBED_TOKENS: embedding,
            },
        )

    def test_tied_head_can_be_omitted_from_checkpoint(self):
        validate_keys(
            [[PUBLISHED_VISION, PUBLISHED_PROJECTION], [EMBED_TOKENS]],
            [NATIVE_VISION, NATIVE_PROJECTION, EMBED_TOKENS, LM_HEAD],
            tied_embeddings=True,
            pipeline_parallel=False,
        )
        with self.assertRaisesRegex(ValueError, r"missing=.*lm_head.weight"):
            validate_keys(
                [[EMBED_TOKENS]],
                [EMBED_TOKENS, LM_HEAD],
                tied_embeddings=False,
                pipeline_parallel=False,
            )

    def test_reject_duplicate_and_unexpected_checkpoint_keys(self):
        for shards in (
            [[PUBLISHED_VISION, NATIVE_VISION]],
            [[PUBLISHED_VISION], [NATIVE_VISION]],
        ):
            with (
                self.subTest(shards=shards),
                self.assertRaisesRegex(ValueError, "Duplicate"),
            ):
                validate_keys(
                    shards,
                    [NATIVE_VISION],
                    tied_embeddings=True,
                    pipeline_parallel=False,
                )
        with self.assertRaisesRegex(ValueError, r"unexpected=.*lm_head.weight"):
            validate_keys(
                [[EMBED_TOKENS, LM_HEAD]],
                [EMBED_TOKENS],
                tied_embeddings=True,
                pipeline_parallel=False,
            )

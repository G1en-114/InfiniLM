"""Checkpoint names for the Gemma 4 Unified conditional-generation model."""

EMBED_TOKENS = "model.language_model.embed_tokens.weight"
LM_HEAD = "lm_head.weight"


def remap_weights(weights):
    """Map published and current Transformers vision keys to the same names."""
    remapped = {}
    for name, weight in weights.items():
        if name == "model.embed_vision.embedding_projection.weight":
            name = "model.embed_vision.multimodal_embedder.embedding_projection.weight"
        elif name.startswith("model.vision_embedder."):
            name = "model.embed_vision." + name.removeprefix("model.vision_embedder.")
        if name in remapped:
            raise ValueError(f"Duplicate Gemma 4 Unified checkpoint key: {name}")
        remapped[name] = weight
    return remapped


def validate_metadata(
    shard_shapes, expected_shapes, *, tied_embeddings, pipeline_parallel
):
    """Check logical names and shapes across all shards before publishing weights."""
    checkpoint_shapes = {}
    for shapes in shard_shapes:
        remapped = remap_weights(shapes)
        duplicates = checkpoint_shapes.keys() & remapped.keys()
        if duplicates:
            raise ValueError(
                f"Duplicate Gemma 4 Unified checkpoint keys: {sorted(duplicates)}"
            )
        checkpoint_shapes.update(remapped)

    if (
        tied_embeddings
        and EMBED_TOKENS in checkpoint_shapes
        and LM_HEAD in expected_shapes
    ):
        checkpoint_shapes.setdefault(LM_HEAD, checkpoint_shapes[EMBED_TOKENS])
    missing = expected_shapes.keys() - checkpoint_shapes.keys()
    unexpected = (
        set()
        if pipeline_parallel
        else checkpoint_shapes.keys() - expected_shapes.keys()
    )
    if missing or unexpected:
        raise ValueError(
            "Gemma 4 Unified checkpoint keys differ from the model "
            f"(missing={sorted(missing)}, unexpected={sorted(unexpected)})"
        )

    for name, expected in expected_shapes.items():
        actual = tuple(checkpoint_shapes[name])
        if actual != expected:
            raise ValueError(
                f"Gemma 4 Unified checkpoint shape for {name!r}: "
                f"expected {expected}, got {actual}"
            )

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


def validate_keys(shard_keys, expected_keys, *, tied_embeddings, pipeline_parallel):
    """Check logical checkpoint names across all shards before publishing weights."""
    expected_keys = set(expected_keys)
    checkpoint_keys = set()
    for keys in shard_keys:
        names = set(remap_weights(dict.fromkeys(keys)))
        duplicates = checkpoint_keys & names
        if duplicates:
            raise ValueError(
                f"Duplicate Gemma 4 Unified checkpoint keys: {sorted(duplicates)}"
            )
        checkpoint_keys.update(names)

    if tied_embeddings and EMBED_TOKENS in checkpoint_keys and LM_HEAD in expected_keys:
        checkpoint_keys.add(LM_HEAD)
    missing = expected_keys - checkpoint_keys
    unexpected = set() if pipeline_parallel else checkpoint_keys - expected_keys
    if missing or unexpected:
        raise ValueError(
            "Gemma 4 Unified checkpoint keys differ from the model "
            f"(missing={sorted(missing)}, unexpected={sorted(unexpected)})"
        )

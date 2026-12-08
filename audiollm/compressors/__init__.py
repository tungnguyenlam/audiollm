"""Audio token compressors registry and factory."""
from audiollm import config as C
from audiollm.compressors.base import (
    BaseCompressor,
    CompressOutput,
    compute_token_energy,
    exact_budget,
    integrate_and_fire,
    mask_padding,
    pool_contiguous_groups,
)
from audiollm.compressors.cif import CIFCompressor
from audiollm.compressors.heuristics import (
    AffinityCompressor,
    NoMergeCompressor,
    RandomAdjacentCompressor,
    SilenceFirstCompressor,
    UniformMeanCompressor,
)
from audiollm.compressors.info_if import (
    CausalConvMelPredictor,
    CausalMelPredictor,
    InfoIFCompressor,
    build_mel_predictor,
    load_mel_predictor_checkpoint,
)

COMPRESSORS = {
    "none": NoMergeCompressor,
    "uniform_mean": UniformMeanCompressor,
    "random_adjacent": RandomAdjacentCompressor,
    "silence_first": SilenceFirstCompressor,
    "affinity_cos": AffinityCompressor,
    "affinity_l2": AffinityCompressor,
    "info_if": InfoIFCompressor,
    "cif": CIFCompressor,
}


def build_compressor(name: str, hidden_size: int, **kwargs) -> BaseCompressor:
    """Instantiate a compressor by registry name with sensible config defaults."""
    if name not in COMPRESSORS:
        raise ValueError(f"unknown COMPRESSOR {name!r} (expected one of {list(COMPRESSORS)})")
    if name == "none":
        return NoMergeCompressor()
    if name == "uniform_mean":
        return UniformMeanCompressor()
    if name == "random_adjacent":
        return RandomAdjacentCompressor(seed=kwargs.get("seed", C.SEED))
    if name == "silence_first":
        return SilenceFirstCompressor(
            theta_sil=kwargs.get("theta_sil", C.COMPRESS_THETA_SIL),
            stack=kwargs.get("stack", C.STACK),
        )
    if name == "affinity_cos":
        return AffinityCompressor(
            metric="cos",
            max_span=kwargs.get("max_span", C.COMPRESS_MAX_SPAN),
        )
    if name == "affinity_l2":
        return AffinityCompressor(
            metric="l2",
            max_span=kwargs.get("max_span", C.COMPRESS_MAX_SPAN),
        )
    if name == "info_if":
        return InfoIFCompressor(
            predictor=kwargs.get("predictor", None),
            predictor_path=kwargs.get("predictor_path", C.COMPRESS_MEL_PREDICTOR),
            s_floor=kwargs.get("s_floor", C.COMPRESS_S_FLOOR),
            eps=kwargs.get("eps", 1e-4),
            stack=kwargs.get("stack", C.STACK),
            mel_dim=kwargs.get("mel_dim", C.N_MELS),
            seed=kwargs.get("seed", C.SEED),
            predictor_dtype=kwargs.get("predictor_dtype", C.COMPRESS_PREDICTOR_DTYPE),
        )
    if name == "cif":
        default_ret = C.COMPRESS_RETENTION if C.COMPRESS_RETENTION < 1.0 else 0.5
        return CIFCompressor(
            hidden_size=hidden_size,
            cif_hidden=kwargs.get("cif_hidden", C.COMPRESS_CIF_HIDDEN),
            init_retention=kwargs.get("init_retention", default_ret),
            lambda_qty=kwargs.get("lambda_qty", C.COMPRESS_CIF_LAMBDA),
            scale_to_budget=kwargs.get("scale_to_budget", C.COMPRESS_CIF_SCALE),
        )
    raise ValueError(f"unhandled COMPRESSOR {name!r}")


__all__ = [
    "COMPRESSORS",
    "BaseCompressor",
    "CompressOutput",
    "NoMergeCompressor",
    "UniformMeanCompressor",
    "RandomAdjacentCompressor",
    "SilenceFirstCompressor",
    "AffinityCompressor",
    "CausalMelPredictor",
    "CausalConvMelPredictor",
    "build_mel_predictor",
    "load_mel_predictor_checkpoint",
    "InfoIFCompressor",
    "CIFCompressor",
    "build_compressor",
    "compute_token_energy",
    "exact_budget",
    "integrate_and_fire",
    "mask_padding",
    "pool_contiguous_groups",
]

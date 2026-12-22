"""Chatterbox model loading, precision and VRAM handling."""

import ctypes
import ctypes.util
import gc
import logging

import torch

_LOGGER = logging.getLogger(__name__)

try:
    _LIBC = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
    _MALLOC_TRIM = _LIBC.malloc_trim
except (OSError, AttributeError):  # not glibc
    _MALLOC_TRIM = None


def release_memory() -> None:
    """Return freed host and VRAM memory to the system.

    The weights load on the CPU and move to the GPU, which frees their CPU
    copies, but glibc keeps the freed pages in its heap. Measured on Turbo
    bfloat16 that is ~1.6 GiB of RSS until malloc_trim hands it back.
    """
    gc.collect()
    if _MALLOC_TRIM is not None:
        _MALLOC_TRIM(0)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

MODELS = ("standard", "turbo", "nano")
DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
SDPA_BACKENDS = ("auto", "efficient", "math")

# approximate size of the Hugging Face snapshot each model downloads on first start
DOWNLOAD_GB = {"standard": 3.2, "turbo": 4.0, "nano": 3.0}


def configure_sdpa(backend: str) -> None:
    """Restrict which scaled dot product attention kernels PyTorch may pick.

    "efficient" disables the flash and cuDNN kernels, "math" also disables the
    memory efficient kernel. The flags are process wide, so they also apply to
    generations running in executor threads.
    """
    if backend != "auto":
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
    if backend == "math":
        torch.backends.cuda.enable_mem_efficient_sdp(False)

    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        _LOGGER.info(
            "GPU %s (sm_%d%d), torch %s, SDPA kernels: flash=%s cudnn=%s efficient=%s math=%s",
            torch.cuda.get_device_name(),
            major,
            minor,
            torch.__version__,
            torch.backends.cuda.flash_sdp_enabled(),
            torch.backends.cuda.cudnn_sdp_enabled(),
            torch.backends.cuda.mem_efficient_sdp_enabled(),
            torch.backends.cuda.math_sdp_enabled(),
        )


def load_model(name: str, device: str, dtype: str = "float32", s3gen_dtype: str = "float32"):
    """Load a Chatterbox variant, optionally running T3 and the S3Gen flow in lower precision."""
    if name not in MODELS:
        raise ValueError(f"Unknown model: {name}")

    _LOGGER.info(
        "Loading %s model files (the first start downloads about %.1f GB, "
        "which can take a while with no progress shown)...",
        name,
        DOWNLOAD_GB[name],
    )
    # load on the CPU and trim there; see move_to_device
    if name == "standard":
        from chatterbox.tts import ChatterboxTTS

        model = ChatterboxTTS.from_pretrained(device="cpu")
    else:
        from chatterbox.tts_turbo import ChatterboxTurboTTS

        kwargs = {"nano": True} if name == "nano" else {}
        model = ChatterboxTurboTTS.from_pretrained(device="cpu", **kwargs)

    # S3Gen derives its device and dtype from the speech tokenizer's parameters.
    # The tokenizer moves to the CPU after voice preparation and the flow may run
    # in half precision, so read them from the float32 vocoder, which never moves
    # or changes dtype. Voice preparation (fbank, FFT) needs float32.
    s3gen_cls = type(model.s3gen)
    s3gen_cls.device = property(lambda self: next(self.mel2wav.parameters()).device)
    s3gen_cls.dtype = property(lambda self: next(self.mel2wav.parameters()).dtype)

    apply_sdpa_flags_to_perceiver(model.t3)

    if getattr(model.t3, "is_gpt", False):
        drop_causal_mask_buffers(model.t3.tfmr)

    torch_dtype = DTYPES[dtype]
    if torch_dtype != torch.float32:
        cast_t3(model.t3, torch_dtype)
        _LOGGER.info("T3 running in %s", dtype)

    flow_dtype = DTYPES[s3gen_dtype]
    if flow_dtype != torch.float32:
        cast_s3gen_flow(model.s3gen, flow_dtype)
        _LOGGER.info("S3Gen flow running in %s", s3gen_dtype)

    move_to_device(model, device)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return model


def move_to_device(model, device: str) -> None:
    """Move a CPU-loaded, already trimmed model to device.

    Trimming on the GPU (freeing the GPT-2 mask buffers, replacing float32
    weights with half precision copies) leaves holes between live weights that
    the CUDA caching allocator cannot hand back, which showed up as ~1 GiB of
    extra reserved memory for Turbo and Nano. Trimmed on the CPU, only final
    weights reach the GPU. The voice-prep modules go last, so moving them back
    to the CPU after embedding the voices frees the end of the allocation.
    """
    model.t3.to(device)
    model.s3gen.flow.to(device)
    model.s3gen.mel2wav.to(device)
    model.s3gen.to(device)  # speech tokenizer, speaker encoder, remaining buffers
    model.ve.to(device)
    if model.conds is not None:
        model.conds = model.conds.to(device)
    model.device = device


def embed_voice(model, voice_ref: str):
    """Embed a reference voice and return the conditionals to generate with.

    The CAMPPlus embedding comes back with its autograd graph attached, which
    keeps about 270 MiB of activations alive, so it is detached.
    """
    model.prepare_conditionals(voice_ref)

    gen = model.conds.gen
    for key in gen:
        if torch.is_tensor(gen[key]):
            gen[key] = gen[key].detach()
    return model.conds


def drop_voice_encoders(model) -> None:
    """Free the modules that only embed_voice needs, once every voice is embedded.

    Those are the S3 speech tokenizer, the CAMPPlus speaker encoder and the voice
    encoder: about 500 MiB. Moving them to the CPU only shifted that into host
    RAM. Changing a voice afterwards needs a restart.
    """
    # safe because load_model pointed S3Gen's device and dtype at the vocoder
    model.s3gen.tokenizer = None
    model.s3gen.speaker_encoder = None
    model.ve = None

    release_memory()


def apply_sdpa_flags_to_perceiver(t3: torch.nn.Module) -> None:
    """Make the standard model's perceiver respect configure_sdpa.

    Chatterbox's perceiver wraps its attention in torch.backends.cuda.sdp_kernel
    with flash, math and memory efficient enabled (cuDNN defaults to enabled),
    which switches flash and cuDNN attention back on inside that block whatever
    the process-wide flags say. Call after configure_sdpa. Turbo and Nano have
    no perceiver.
    """
    flags = {
        "enable_flash": torch.backends.cuda.flash_sdp_enabled(),
        "enable_math": torch.backends.cuda.math_sdp_enabled(),
        "enable_mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "enable_cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
    }
    for module in t3.modules():
        if getattr(module, "flash_config", None) is not None:
            module.flash_config = dict(flags)


def drop_causal_mask_buffers(tfmr: torch.nn.Module) -> None:
    """Free the per-layer causal mask buffers of a GPT-2 backbone.

    transformers 4.x registers a (1, 1, n_positions, n_positions) bool mask in
    every GPT-2 attention layer. Turbo and Nano use n_positions=8196, so that is
    64 MiB per layer: 1.5 GiB for Turbo, 0.75 GiB for Nano. The SDPA attention
    path never reads it; only the eager fallback (output_attentions or head_mask)
    does, and with the buffer gone that fails loudly instead of running.
    transformers 5 no longer has the buffer.
    """
    if tfmr.config._attn_implementation != "sdpa":
        return

    freed = 0
    for module in tfmr.modules():
        mask = module._buffers.get("bias")
        if mask is not None and mask.dtype == torch.bool:
            freed += mask.numel() * mask.element_size()
            del module._buffers["bias"]

    if freed:
        _LOGGER.info("Freed %.0f MiB of unused GPT-2 causal mask buffers", freed / 2**20)


def cast_t3(t3: torch.nn.Module, dtype: torch.dtype) -> None:
    """Cast T3 (the text to speech token model) to dtype.

    Chatterbox has no dtype option. The speaker embedding and emotion value
    come from float32 encoders, so they are cast on the way into the
    conditioning encoder, and speech logits are cast back to float32 so
    CFG, top-p and sampling stay in full precision.
    """
    t3.to(dtype=dtype)

    def cast_cond(_module, args):
        # T3Cond.to leaves integer tensors (prompt speech tokens) alone
        args[0].to(dtype=dtype)

    t3.cond_enc.register_forward_pre_hook(cast_cond)
    t3.speech_head.register_forward_hook(lambda _module, _args, out: out.float())


def cast_s3gen_flow(s3gen: torch.nn.Module, dtype: torch.dtype) -> None:
    """Run the S3Gen flow (speech tokens to mel spectrogram) in dtype.

    The CFM decoder already casts its inputs to its own dtype, but the conformer
    encoder does not, so the call runs under autocast and the mels come back as
    float32. The HiFT vocoder stays in float32 because its STFT needs it.
    """
    flow = s3gen.flow
    flow.to(dtype=dtype)
    inference = flow.inference

    def autocast_inference(*args, **kwargs):
        # the model is cast on the CPU and moved afterwards, so check at call time
        device_type = next(flow.parameters()).device.type
        with torch.autocast(device_type=device_type, dtype=dtype):
            out = inference(*args, **kwargs)
        return tuple(o.float() if torch.is_tensor(o) and o.is_floating_point() else o for o in out)

    flow.inference = autocast_inference

"""Image generation backends for different providers."""

import io
import json
import logging
import pathlib
import threading
from abc import ABC, abstractmethod
from typing import Literal

from PIL import Image
from pydantic import BaseModel, Field

from . import game_log
from .config import settings

logger = logging.getLogger(__name__)


def _log_render(stage: str, prompt: str, references: int, **extra: object) -> None:
    """Record the exact prompt a local pipeline is about to run.

    Inside a game it goes to the game's log; on the standalone image server, which
    has no game, it goes to the app log.
    """
    if game_log.current_game():
        game_log.record(
            f"Image render: {stage}",
            {"prompt": prompt, "settings": {"references": references, **extra}},
        )
    else:
        logger.info(f"Image render: {stage} ({references} refs): {prompt}")


# Serializes GPU inference. Local FLUX pipelines share one CUDA context and use
# CPU offload hooks, so they are NOT safe to run concurrently — parallel calls
# (e.g. generating several portraits at once) corrupt CUDA state ("invalid
# argument"). All FLUX generation acquires this lock so the GPU does one image
# at a time; concurrent callers simply queue.
_GPU_LOCK = threading.Lock()


# --- Art styles -----------------------------------------------------------------
# Named style anchors ("Hearthstone", "ArtStation") are far more effective than
# adjective lists because FLUX has seen millions of labeled examples and can
# reproduce the exact aesthetic on demand. Each game picks one of these; the
# chosen suffix is appended to every prompt (portraits and scenes alike) so the
# whole adventure shares one visual language.

PAINTERLY_HERO_STYLE = (
    "Hearthstone card art, World of Warcraft Blizzard Entertainment concept art, "
    "vibrant saturated colors, hand-painted digital illustration, visible painterly "
    "brushstrokes, exaggerated heroic proportions, chunky oversized armor and "
    "weapons, bold clear silhouette with strong outline, warm inviting lighting, "
    "bright warm face illumination, strong rim lighting separating figure from "
    "background, whimsical light-hearted fantasy tone, no photorealism, no text, "
    "no watermarks"
)

ARTSTATION_REALISM_STYLE = (
    "highly detailed semi-realistic digital fantasy painting, ArtStation trending, "
    "cinematic dramatic lighting, realistic materials and rendering, concept art, "
    "intricate detail, lifelike faces, no text, no watermark"
)

ART_STYLES: dict[str, str] = {
    "painterly_hero": PAINTERLY_HERO_STYLE,
    "artstation_realism": ARTSTATION_REALISM_STYLE,
}


def resolve_art_style(art_style: str | None) -> str | None:
    """Map an art-style key to its prompt suffix.

    Returns the suffix string for a known key, or None if `art_style` is None or
    unrecognized (callers then fall back to their own default suffix).
    """
    if not art_style:
        return None
    return ART_STYLES.get(art_style.lower())


class SceneSubject(BaseModel):
    """One figure or object a scene illustration shows, as the scene writer framed it.

    `reference` is the index of this subject's portrait in the scene's reference
    images, or None when it has none (drawn from its description alone). `box` is
    where it stands in the frame and how big it is: [top, left, bottom, right] on a
    0-1000 grid, like FLUX 3's layout boxes.
    """

    name: str
    kind: Literal["character", "object"] = "character"
    description: str = ""
    action: str = ""
    box: list[int] | None = Field(default=None, min_length=4, max_length=4)
    reference: int | None = None


def describe_subjects(subjects: list[SceneSubject] | None) -> str:
    """The subjects as one sentence, for backends that take a plain prompt."""
    parts = [
        f"{s.name} {s.action}".strip() if s.action else s.name for s in subjects or []
    ]
    return f"In the image: {'; '.join(parts)}." if parts else ""


def _filter_cloud_references(
    reference_images: list[pathlib.Path] | None,
) -> list[pathlib.Path]:
    """Drop reference images before sending them to a CLOUD backend, unless allowed.

    Player profile photos are sensitive; when ALLOW_CLOUD_IMAGE_UPLOAD is False
    (default), a cloud image backend must not upload any reference image. Local
    backends run on-device and must NOT call this.
    """
    refs = list(reference_images or [])
    if refs and not settings.ALLOW_CLOUD_IMAGE_UPLOAD:
        logger.warning(
            "Cloud image backend: dropping %d reference image(s) to keep player "
            "photos on-device (set ALLOW_CLOUD_IMAGE_UPLOAD=true to override).",
            len(refs),
        )
        return []
    return refs


def _pad_to_square(img: "Image.Image", size: int, bg=(20, 20, 20)) -> "Image.Image":
    """Resize preserving aspect ratio (longest side = size) and pad to a square.

    Squishing a 3:4 portrait into a square distorts the face and hurts likeness;
    padding keeps proportions so faces (and details like glasses) survive as a
    scene reference.
    """
    img = img.convert("RGB").copy()
    img.thumbnail((size, size), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), bg)
    canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    return canvas


def _load_portrait_reference(path: pathlib.Path, max_side: int = 1024) -> "Image.Image":
    """Load a photo reference for a character portrait.

    Preserves aspect ratio (unlike scene references, which are squared) and caps
    the longest side so facial detail survives while staying FLUX-friendly.
    """
    img = Image.open(path).convert("RGB")
    scale = max_side / max(img.size)
    if scale < 1:
        img = img.resize(
            (int(img.width * scale), int(img.height * scale)), Image.LANCZOS
        )
    return img


class ImageGenerator(ABC):
    """Abstract base class for image generation backends."""

    def _style_suffix(self, art_style: str | None) -> str:
        """Resolve the style suffix to append to prompts for a given style key.

        Falls back to this backend's default GAME_ART_STYLE when the key is None
        or unknown. Backends without a GAME_ART_STYLE attribute get an empty
        suffix.
        """
        resolved = resolve_art_style(art_style)
        if resolved is not None:
            return resolved
        return getattr(self, "GAME_ART_STYLE", "")

    @abstractmethod
    def generate_character_image(
        self,
        prompt: str,
        output_path: pathlib.Path,
        reference_images: list[pathlib.Path] | None = None,
        art_style: str | None = None,
    ) -> pathlib.Path | None:
        """Generate a character portrait image.

        Args:
            prompt: Detailed text prompt for image generation
            output_path: Where to save the generated image
            reference_images: Optional reference images (e.g. a player's profile
                photo) so the generated hero resembles the person/subject shown.
            art_style: Optional art-style key ("painterly_hero",
                "artstation_realism"); None uses the backend default.

        Returns:
            Path to saved image or None if generation failed
        """
        pass

    @abstractmethod
    def generate_scene_image(
        self,
        prompt: str,
        output_path: pathlib.Path,
        reference_images: list[pathlib.Path] | None = None,
        art_style: str | None = None,
        subjects: list[SceneSubject] | None = None,
    ) -> pathlib.Path | None:
        """Generate a scene image with optional character references.

        Args:
            prompt: Detailed text prompt for scene composition
            output_path: Where to save the generated image
            reference_images: Optional list of character/asset images for consistency
            art_style: Optional art-style key ("painterly_hero",
                "artstation_realism"); None uses the backend default.
            subjects: Who and what is in frame, with their actions and boxes; each
                one's `reference` indexes `reference_images`.

        Returns:
            Path to saved image or None if generation failed
        """
        pass


class GeminiImageGenerator(ImageGenerator):
    """Image generator using Google Gemini API."""

    def __init__(self, api_key: str):
        from google import genai as genai_client

        self.client = genai_client.Client(api_key=api_key)

    def _render(
        self,
        prompt: str,
        output_path: pathlib.Path,
        reference_images: list[pathlib.Path] | None,
        art_style: str | None,
        *,
        kind: str,
        config=None,
    ) -> pathlib.Path | None:
        """Send the prompt and any permitted references; save the returned image."""
        try:
            from google.genai import types as genai_types

            content_parts = [f"{prompt} {self._style_suffix(art_style)}".strip()]

            # Reference images (e.g. a player's profile photo) are only uploaded to
            # this cloud backend when explicitly allowed; otherwise dropped.
            refs = [pathlib.Path(r) for r in _filter_cloud_references(reference_images)]
            for ref_path in refs:
                if ref_path.exists():
                    content_parts.append(
                        genai_types.Part.from_bytes(
                            data=ref_path.read_bytes(), mime_type="image/png"
                        )
                    )
            if refs:
                logger.info(f"✓ Gemini: Using {len(refs)} reference images")

            response = self.client.models.generate_content(
                model=settings.GEMINI_IMAGE_MODEL,
                contents=content_parts,
                config=config,
            )

            for part in response.candidates[0].content.parts:  # type: ignore[index]
                if getattr(part, "inline_data", None) and getattr(
                    part.inline_data, "data", None
                ):
                    Image.open(io.BytesIO(part.inline_data.data)).save(output_path)
                    logger.info(f"✓ Gemini: Saved {kind} image to {output_path}")
                    return output_path

            logger.warning(f"Gemini returned no {kind} image")
            return None

        except Exception as e:
            logger.error(f"Gemini {kind} image generation failed: {e}")
            return None

    def generate_character_image(
        self,
        prompt: str,
        output_path: pathlib.Path,
        reference_images: list[pathlib.Path] | None = None,
        art_style: str | None = None,
    ) -> pathlib.Path | None:
        return self._render(
            prompt, output_path, reference_images, art_style, kind="character"
        )

    def generate_scene_image(
        self,
        prompt: str,
        output_path: pathlib.Path,
        reference_images: list[pathlib.Path] | None = None,
        art_style: str | None = None,
        subjects: list[SceneSubject] | None = None,
    ) -> pathlib.Path | None:
        from google.genai import types as genai_types

        return self._render(
            f"{prompt} {describe_subjects(subjects)}".strip(),
            output_path,
            reference_images,
            art_style,
            kind="scene",
            config=genai_types.GenerateContentConfig(response_modalities=["image"]),
        )


class LocalFluxBackend(ImageGenerator):
    """What the on-device FLUX backends share: device choice, seeds and sizes."""

    device: str = "cpu"
    cpu_offload_enabled: bool = False

    def _get_device(self) -> str:
        import torch

        if settings.IMAGE_DEVICE != "auto":
            return settings.IMAGE_DEVICE
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        logger.warning("No GPU detected, using CPU (will be very slow)")
        return "cpu"

    def _make_generator(self):
        import torch

        gen_device = "cpu" if self.cpu_offload_enabled else self.device
        try:
            return torch.Generator(device=gen_device)
        except Exception:
            return torch.Generator()

    def _scene_size(self) -> tuple:
        """(width, height) for a scene render, trimmed on MPS.

        Unified-memory Macs pay a full attention allocation with no flash
        kernel, so a smaller canvas cuts peak memory sharply. CUDA keeps the
        full size.
        """
        if self.device == "mps":
            return (
                settings.FLUX_KLEIN_MPS_SCENE_WIDTH,
                settings.FLUX_KLEIN_MPS_SCENE_HEIGHT,
            )
        return settings.FLUX_KLEIN_SCENE_WIDTH, settings.FLUX_KLEIN_SCENE_HEIGHT

    def _portrait_size(self) -> tuple:
        """(width, height) for a character portrait, trimmed on MPS."""
        if self.device == "mps":
            return (
                settings.FLUX_KLEIN_MPS_PORTRAIT_WIDTH,
                settings.FLUX_KLEIN_MPS_PORTRAIT_HEIGHT,
            )
        return (
            settings.FLUX_KLEIN_PORTRAIT_WIDTH,
            settings.FLUX_KLEIN_PORTRAIT_HEIGHT,
        )

    def _device_vram_gb(self) -> float | None:
        """Total VRAM of the active accelerator in GB, or None if unknown.

        Used to decide between model-level and sequential CPU offload. MPS shares
        unified memory with the host, so there is no dedicated-VRAM figure to gate
        on — return None there to keep the existing model-offload behaviour.
        """
        import torch

        try:
            if self.device == "cuda":
                return torch.cuda.get_device_properties(0).total_memory / 1e9
        except Exception:
            pass
        return None


class FluxKleinImageGenerator(LocalFluxBackend):
    """Image generator using FLUX.2 Klein [9B or 4B] — native multi-reference.

    - Native multi-image: pass image=[img1, img2, ...] directly, no stitching.
    - The 9B distilled model needs only 4 denoising steps.

    Memory strategy (both the 9B transformer and Qwen3-8B text encoder are large):
    - On CUDA, quantize BOTH modules with bitsandbytes (FLUX_KLEIN_QUANTIZATION,
      default "nf4") so model-level CPU offload keeps the active module resident
      — ~12-20 s/image on a 10 GB card at bf16-equivalent quality.
    - Otherwise (MPS, or bitsandbytes unavailable) fall back to a bf16 pipeline
      with model-level offload where a module fits, else sequential offload.
    """

    GAME_ART_STYLE = PAINTERLY_HERO_STYLE

    def __init__(self):
        try:
            import torch
            from diffusers import Flux2KleinPipeline

            logger.info(f"Initializing FLUX.2 Klein: {settings.FLUX_KLEIN_MODEL}")
            self.device = self._get_device()
            logger.info(f"Using device: {self.device}")
            self.torch_dtype = torch.float32 if self.device == "cpu" else torch.bfloat16

            hf_token = settings.HUGGING_FACE_HUB_TOKEN or None
            self.cpu_offload_enabled = False

            # Fast path: bitsandbytes-quantized transformer + text encoder on CUDA.
            # Both modules are loaded already quantized, so model-level CPU offload
            # only ever moves a small (~5 GB) module onto the GPU — no crash, and the
            # active module stays resident during compute (bitsandbytes has fast 4-bit
            # CUDA kernels, unlike GGUF/quanto on this build).
            klein_quant = settings.FLUX_KLEIN_QUANTIZATION.lower()
            use_bnb = self.device == "cuda" and klein_quant in ("nf4", "int8")
            if use_bnb:
                try:
                    self.pipe = self._load_bnb_pipeline(
                        Flux2KleinPipeline, klein_quant, hf_token
                    )
                    self.pipe.enable_model_cpu_offload(device=self.device)
                    self.cpu_offload_enabled = True
                    logger.info(
                        f"✓ Klein loaded via bitsandbytes ({klein_quant}) "
                        "with model CPU offload"
                    )
                except Exception as bnb_err:
                    logger.warning(
                        f"bitsandbytes quantization unavailable ({bnb_err}); "
                        "falling back to bfloat16 pipeline"
                    )
                    use_bnb = False

            if use_bnb:
                # Quantized pipeline is fully configured above; skip the bf16 path.
                self._finalize_vae()
                logger.info("✓ FLUX.2 Klein pipeline ready")
                return

            # GGUF fast path (the MPS counterpart to bitsandbytes above). A
            # quantized transformer plus the bf16 encoder fits in 32 GB, so the
            # pipeline runs fully resident and skips the offload paging that
            # dominates the bf16 path on unified memory.
            if settings.FLUX_KLEIN_GGUF_TRANSFORMER:
                try:
                    self.pipe = self._load_klein_gguf_pipeline(
                        Flux2KleinPipeline, hf_token
                    )
                    try:
                        self.pipe = self.pipe.to(self.device)
                        self.cpu_offload_enabled = False
                        logger.info(
                            "✓ Klein GGUF pipeline resident on "
                            f"{self.device} (no CPU offload)"
                        )
                    except Exception as place_err:
                        # Smaller machine than expected — fall back to offload
                        # rather than dying, still with the small transformer.
                        logger.warning(
                            f"Direct {self.device} placement failed ({place_err}); "
                            "enabling model CPU offload"
                        )
                        self.pipe.enable_model_cpu_offload(device=self.device)
                        self.cpu_offload_enabled = True
                    self._finalize_vae()
                    logger.info("✓ FLUX.2 Klein pipeline ready (GGUF)")
                    return
                except Exception as gguf_err:
                    logger.warning(
                        f"Klein GGUF load failed ({gguf_err}); "
                        "falling back to bfloat16 pipeline"
                    )

            # Fallback path: full bfloat16 pipeline with CPU offload.
            self.pipe = Flux2KleinPipeline.from_pretrained(
                settings.FLUX_KLEIN_MODEL,
                torch_dtype=self.torch_dtype,
                token=hf_token,
                local_files_only=settings.IMAGE_HF_OFFLINE,
            )

            if settings.IMAGE_ENABLE_CPU_OFFLOAD and self.device != "cpu":
                try:
                    # bfloat16 Klein loads TWO oversized modules: the 9B transformer
                    # (~18 GB) and a Qwen3-8B text encoder (~16 GB). model-level offload
                    # moves whole modules onto the GPU one at a time, so it only works
                    # when a single module fits in VRAM. On a small card neither does:
                    # the giant .to() device move overcommits VRAM and hard-crashes
                    # (Windows access violation). enable_sequential_cpu_offload() pages
                    # weights at the layer level, running on ~2 GB VRAM (slower per
                    # step, but Klein needs only 4 steps). For fast generation on a
                    # small card, prefer FLUX_KLEIN_QUANTIZATION=nf4 (the CUDA path
                    # above) over this bf16 fallback.
                    vram_gb = self._device_vram_gb()
                    fits_whole_module = vram_gb is None or vram_gb >= 21.0

                    if not fits_whole_module:
                        self.pipe.enable_sequential_cpu_offload(device=self.device)
                        logger.info(
                            f"✓ Sequential CPU offload enabled (bfloat16; VRAM "
                            f"{vram_gb:.0f} GB too small for whole-module offload)"
                        )
                    else:
                        self.pipe.enable_model_cpu_offload(device=self.device)
                        logger.info("✓ Model CPU offload enabled (bfloat16 model)")
                    self.cpu_offload_enabled = True
                except Exception as offload_err:
                    logger.warning(
                        f"CPU offload unavailable ({offload_err}); "
                        f"placing directly on {self.device}"
                    )
                    self.pipe = self.pipe.to(self.device)
            else:
                self.pipe = self.pipe.to(self.device)

            self._finalize_vae()
            logger.info("✓ FLUX.2 Klein pipeline ready")

        except ImportError as e:
            raise ImportError(
                "FLUX.2 Klein needs the local image dependencies (diffusers>=0.38):\n"
                "  uv sync --group local-image\n"
                f"Error: {e}"
            ) from e

    def _load_klein_gguf_pipeline(self, pipeline_cls, hf_token):
        """Assemble Klein with a pre-quantized GGUF transformer.

        Only the transformer is quantized — the published GGUF repos do not
        ship the Qwen3-8B encoder — so the encoder, VAE and tokenizer come from
        the original repo at bf16.
        """
        import os

        from diffusers import Flux2Transformer2DModel
        from diffusers.quantizers.quantization_config import GGUFQuantizationConfig
        from huggingface_hub import hf_hub_download

        t_repo, t_file = settings.FLUX_KLEIN_GGUF_TRANSFORMER.split(":", 1)
        offline = settings.IMAGE_HF_OFFLINE

        logger.info(f"Loading Klein GGUF transformer: {t_file} from {t_repo}")
        transformer_path = hf_hub_download(
            repo_id=t_repo, filename=t_file, token=hf_token, local_files_only=offline
        )
        # from_single_file needs the transformer subfolder config, not the
        # pipeline root. Resolve it out of the local cache.
        config_dir = os.path.dirname(
            hf_hub_download(
                repo_id=settings.FLUX_KLEIN_MODEL,
                filename="transformer/config.json",
                token=hf_token,
                local_files_only=offline,
            )
        )
        transformer = Flux2Transformer2DModel.from_single_file(
            transformer_path,
            quantization_config=GGUFQuantizationConfig(compute_dtype=self.torch_dtype),
            torch_dtype=self.torch_dtype,
            config=config_dir,
            token=hf_token,
        )
        logger.info(
            f"✓ Klein GGUF transformer loaded (in_channels="
            f"{getattr(transformer.config, 'in_channels', '?')})"
        )

        logger.info("Assembling Klein pipeline (encoder + VAE from original repo)...")
        pipe = pipeline_cls.from_pretrained(
            settings.FLUX_KLEIN_MODEL,
            transformer=transformer,
            torch_dtype=self.torch_dtype,
            token=hf_token,
            local_files_only=offline,
        )
        logger.info("✓ Klein GGUF pipeline assembled")
        return pipe

    def _load_bnb_pipeline(self, pipeline_cls, klein_quant: str, hf_token):
        """Load Klein with bitsandbytes-quantized transformer + text encoder.

        Both large modules are quantized on load so that model-level CPU offload
        only ever moves a small (~5 GB) module onto the GPU. The transformer is
        loaded and quantized to the GPU first so its host-RAM copy is freed before
        the 16 GB text encoder loads (avoids OOM on a 32 GB machine).
        """
        import gc

        from diffusers import BitsAndBytesConfig as DiffusersBnbConfig
        from diffusers import Flux2Transformer2DModel
        from transformers import AutoModel
        from transformers import BitsAndBytesConfig as TransformersBnbConfig

        load_in_4bit = klein_quant == "nf4"

        def _diffusers_cfg():
            if load_in_4bit:
                return DiffusersBnbConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=self.torch_dtype,
                )
            return DiffusersBnbConfig(load_in_8bit=True)

        def _transformers_cfg():
            if load_in_4bit:
                return TransformersBnbConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=self.torch_dtype,
                )
            return TransformersBnbConfig(load_in_8bit=True)

        model = settings.FLUX_KLEIN_MODEL

        offline = settings.IMAGE_HF_OFFLINE

        logger.info(f"Loading Klein transformer ({klein_quant}) via bitsandbytes...")
        transformer = Flux2Transformer2DModel.from_pretrained(
            model,
            subfolder="transformer",
            quantization_config=_diffusers_cfg(),
            torch_dtype=self.torch_dtype,
            token=hf_token,
            local_files_only=offline,
        )
        gc.collect()

        logger.info(f"Loading Klein text encoder ({klein_quant}) via bitsandbytes...")
        text_encoder = AutoModel.from_pretrained(
            model,
            subfolder="text_encoder",
            quantization_config=_transformers_cfg(),
            torch_dtype=self.torch_dtype,
            token=hf_token,
            local_files_only=offline,
        )
        gc.collect()

        return pipeline_cls.from_pretrained(
            model,
            transformer=transformer,
            text_encoder=text_encoder,
            torch_dtype=self.torch_dtype,
            token=hf_token,
            local_files_only=offline,
        )

    def _patch_vae_decode_dtype(self) -> None:
        """Make VAE decoding tolerant of a latent/weight dtype mismatch.

        The Flux2 pipelines hand `latents` straight to `vae.decode()` without
        casting, so if the VAE's weights are float32 while the transformer runs in
        bfloat16 the decode dies with "Input type (struct c10::BFloat16) and bias
        type (float) should be the same". Accelerate's offload hooks normally hide
        this by aligning inputs, so it only surfaces when those hooks are absent.

        Casting the small latent tensor to the VAE's own dtype fixes it at the
        source, for every pipeline sharing this VAE, regardless of offload mode.
        """
        try:
            vae = self.pipe.vae
        except AttributeError:
            return
        if getattr(vae, "_decode_dtype_patched", False):
            return
        original_decode = vae.decode

        def decode(z, *args, **kwargs):
            try:
                target = next(vae.post_quant_conv.parameters()).dtype
                if hasattr(z, "dtype") and z.dtype != target:
                    z = z.to(target)
            except Exception:  # noqa: BLE001 - never block a decode over this
                pass
            return original_decode(z, *args, **kwargs)

        try:
            vae.decode = decode
            vae._decode_dtype_patched = True
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Could not patch VAE decode dtype: {e}")

    def _finalize_vae(self) -> None:
        """Enable VAE slicing/tiling to reduce peak memory during decode."""
        try:
            self.pipe.vae.enable_slicing()
            if self.device != "mps":
                self.pipe.vae.enable_tiling()
        except Exception:
            pass
        # Guard against latent/VAE dtype mismatches at decode time (see above).
        self._patch_vae_decode_dtype()

    def generate_character_image(
        self,
        prompt: str,
        output_path: pathlib.Path,
        reference_images: list[pathlib.Path] | None = None,
        art_style: str | None = None,
    ) -> pathlib.Path | None:
        """Generate a character portrait.

        With a reference image (e.g. a player's profile photo), Klein keeps the
        subject's likeness natively while restyling them as the described hero.
        Without one, it's plain text-to-image.
        """
        try:
            suffix = self._style_suffix(art_style)
            portrait_w, portrait_h = self._portrait_size()
            ref = None
            if reference_images:
                p = pathlib.Path(reference_images[0])
                if p.exists():
                    ref = _load_portrait_reference(p)
                else:
                    logger.warning(f"Reference image not found: {p}")

            enhanced_prompt = (
                f"{prompt} | full-body or 3/4 view character portrait, neutral background. "
                f"{suffix}"
            )
            logger.info(
                "FLUX.2 Klein: Generating character portrait%s...",
                " from reference photo" if ref is not None else "",
            )
            kwargs = dict(
                prompt=enhanced_prompt,
                guidance_scale=settings.FLUX_KLEIN_GUIDANCE_SCALE,
                num_inference_steps=settings.FLUX_KLEIN_NUM_INFERENCE_STEPS,
                height=portrait_h,
                width=portrait_w,
                generator=self._make_generator(),
            )
            if ref is not None:
                kwargs["image"] = [ref]
            _log_render(
                "portrait", enhanced_prompt, int(ref is not None), output=output_path
            )
            with _GPU_LOCK:
                image = self.pipe(**kwargs).images[0]
            image.save(output_path)
            logger.info(f"✓ FLUX.2 Klein: Saved character image to {output_path}")
            return output_path
        except Exception as e:
            logger.error(f"FLUX.2 Klein character generation failed: {e}")
            return None

    def generate_scene_image(
        self,
        prompt: str,
        output_path: pathlib.Path,
        reference_images: list[pathlib.Path] | None = None,
        art_style: str | None = None,
        subjects: list[SceneSubject] | None = None,
    ) -> pathlib.Path | None:
        try:
            suffix = self._style_suffix(art_style)
            prompt = f"{prompt} {describe_subjects(subjects)}".strip()
            scene_w, scene_h = self._scene_size()
            if reference_images:
                # MPS has no flash-attention kernel and materializes the full
                # attention matrix in one allocation, so multiple 1024px
                # references OOM the GPU — use a smaller reference size there.
                # CUDA stays at full size. Attention cost scales ~quadratically
                # with this, so a smaller size cuts peak memory sharply.
                existing = []
                for p in reference_images:
                    p = pathlib.Path(p)
                    if p.exists():
                        existing.append(p)
                    else:
                        logger.warning(f"Reference image not found: {p}")

                # Reference resolution drives how much identity (face, outfit,
                # gear) survives into the scene. The scene builder already caps and
                # prioritizes references (IMAGE_MAX_SCENE_REFERENCES), so we can
                # afford higher sizes here for coherence: 1–2 references at 768,
                # and 3 at the configured floor (640 by default). Higher = slower
                # (attention grows ~quadratically; multi-ref pages on a 10GB card)
                # but far more consistent characters — the intended trade.
                if self.device == "mps":
                    ref_size = settings.FLUX_KLEIN_MPS_REFERENCE_SIZE
                elif len(existing) <= 2:
                    ref_size = max(settings.FLUX_KLEIN_REFERENCE_SIZE, 768)
                else:
                    ref_size = settings.FLUX_KLEIN_REFERENCE_SIZE

                # Pad (don't squish) so the portrait's proportions — and the face —
                # are preserved rather than distorted into a square.
                refs = [_pad_to_square(Image.open(p), ref_size) for p in existing]

                n = len(refs)
                enhanced_prompt = (
                    f"Keep all {n} reference character(s) consistent — same face, "
                    f"hair, clothing and gear. {prompt}. "
                    f"Wide cinematic composition, landscape orientation. {suffix}"
                )
                logger.info(
                    f"FLUX.2 Klein: Generating scene with {n} native reference image(s)..."
                )
                _log_render("scene", enhanced_prompt, n)
                with _GPU_LOCK:
                    result = self.pipe(
                        prompt=enhanced_prompt,
                        image=refs,
                        guidance_scale=settings.FLUX_KLEIN_GUIDANCE_SCALE,
                        num_inference_steps=settings.FLUX_KLEIN_NUM_INFERENCE_STEPS,
                        height=scene_h,
                        width=scene_w,
                        generator=self._make_generator(),
                    ).images[0]
            else:
                enhanced_prompt = (
                    f"{prompt}. Wide cinematic composition, landscape orientation. "
                    f"{suffix}"
                )
                logger.info("FLUX.2 Klein: Generating scene (no references)...")
                _log_render("scene", enhanced_prompt, 0)
                with _GPU_LOCK:
                    result = self.pipe(
                        prompt=enhanced_prompt,
                        guidance_scale=settings.FLUX_KLEIN_GUIDANCE_SCALE,
                        num_inference_steps=settings.FLUX_KLEIN_NUM_INFERENCE_STEPS,
                        height=scene_h,
                        width=scene_w,
                        generator=self._make_generator(),
                    ).images[0]

            result.save(output_path)
            logger.info(f"✓ FLUX.2 Klein: Saved scene to {output_path}")
            return output_path

        except Exception as e:
            logger.exception(f"FLUX.2 Klein scene generation failed: {e}")
            return None


class HttpImageGenerator(ImageGenerator):
    """Client backend that offloads generation to the local image server.

    Talks to image_server.py (which hosts a warm local backend) over HTTP, so the
    game process holds no model and no GPU. The server may run on this machine
    (localhost) or another device on the LAN. Implements the same ImageGenerator
    interface, so the rest of the app is unchanged.
    """

    def __init__(self, base_url: str, api_key: str = "", timeout: float = 300.0):
        import httpx

        self._httpx = httpx
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.headers = {"X-API-Key": api_key} if api_key else {}
        logger.info(f"Using image server at {self.base_url}")

    def _post(self, path: str, *, data: dict, files=None) -> bytes | None:
        try:
            resp = self._httpx.post(
                f"{self.base_url}{path}",
                data=data,
                files=files,
                headers=self.headers,
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                logger.error(
                    f"Image server {path} returned {resp.status_code}: {resp.text[:200]}"
                )
                return None
            return resp.content
        except Exception as e:
            logger.error(f"Image server request to {path} failed: {e}")
            return None

    def _render(
        self,
        endpoint: str,
        field: str,
        prompt: str,
        output_path: pathlib.Path,
        references: list[pathlib.Path],
        art_style: str | None,
        subjects: list[SceneSubject] | None = None,
    ) -> pathlib.Path | None:
        """POST the prompt with reference images as `field`; save the returned PNG.

        `subjects` go along as JSON. A reference file that is missing is skipped,
        so each subject's `reference` index is renumbered to match what was sent.
        """
        data: dict[str, str | list[str]] = {"prompt": prompt}
        if art_style:
            data["art_style"] = art_style

        files = []
        sent_index: dict[int, int] = {}
        open_handles = []
        try:
            for i, ref in enumerate(references):
                ref = pathlib.Path(ref)
                if not ref.exists():
                    logger.warning(f"Reference image not found, skipping: {ref}")
                    continue
                fh = ref.open("rb")
                open_handles.append(fh)
                sent_index[i] = len(files)
                files.append((field, (ref.name, fh, "image/png")))
            if subjects:
                data["subjects"] = json.dumps(
                    [
                        s.model_copy(
                            update={"reference": sent_index.get(s.reference)}
                            if s.reference is not None
                            else {}
                        ).model_dump()
                        for s in subjects
                    ]
                )

            png = self._post(endpoint, data=data, files=files or None)
        finally:
            for fh in open_handles:
                fh.close()

        if png is None:
            return None
        pathlib.Path(output_path).write_bytes(png)
        logger.info(f"✓ HTTP: Saved {endpoint} image to {output_path}")
        return output_path

    def generate_character_image(
        self,
        prompt: str,
        output_path: pathlib.Path,
        reference_images: list[pathlib.Path] | None = None,
        art_style: str | None = None,
    ) -> pathlib.Path | None:
        # Only the first reference (the player photo) drives a portrait.
        return self._render(
            "/generate/character",
            "photo",
            prompt,
            output_path,
            (reference_images or [])[:1],
            art_style,
        )

    def generate_scene_image(
        self,
        prompt: str,
        output_path: pathlib.Path,
        reference_images: list[pathlib.Path] | None = None,
        art_style: str | None = None,
        subjects: list[SceneSubject] | None = None,
    ) -> pathlib.Path | None:
        return self._render(
            "/generate/scene",
            "references",
            prompt,
            output_path,
            reference_images or [],
            art_style,
            subjects,
        )


def get_image_generator() -> ImageGenerator:
    """Factory function to get the configured image generator backend.

    Returns:
        ImageGenerator instance based on IMAGE_PROVIDER setting

    Raises:
        ValueError: If IMAGE_PROVIDER is invalid or backend initialization fails
    """
    provider = settings.IMAGE_PROVIDER.lower()

    logger.info(f"Initializing image generator: {provider}")

    if provider == "flux3-klein":
        from .flux3_backend import Flux3KleinImageGenerator

        return Flux3KleinImageGenerator()
    elif provider == "flux-klein":
        return FluxKleinImageGenerator()
    elif provider == "http":
        return HttpImageGenerator(
            base_url=settings.IMAGE_SERVER_URL,
            api_key=settings.IMAGE_SERVER_API_KEY,
            timeout=settings.IMAGE_SERVER_TIMEOUT,
        )
    elif provider == "gemini":
        if not settings.GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is required when IMAGE_PROVIDER='gemini'.")
        return GeminiImageGenerator(api_key=settings.GOOGLE_API_KEY)
    else:
        raise ValueError(
            f"Invalid IMAGE_PROVIDER: {provider}. "
            "Must be 'flux3-klein', 'flux-klein', 'http', or 'gemini'"
        )


def _local_backend_for_server() -> ImageGenerator:
    """Instantiate the local backend the image server should host.

    The server can't use provider 'http' (that would point at itself), so it maps
    'http' to the recommended local backend and otherwise honors IMAGE_PROVIDER.
    """
    provider = settings.IMAGE_PROVIDER.lower()
    if provider == "http":
        logger.info("IMAGE_PROVIDER='http' on the server; hosting 'flux3-klein'.")
        from .flux3_backend import Flux3KleinImageGenerator

        return Flux3KleinImageGenerator()
    return get_image_generator()

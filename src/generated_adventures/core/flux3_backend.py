"""FLUX 3 Image Klein: scenes that place each character in its own box.

FLUX 3 was trained on structured captions written by its prompt upsampler (a
separate 9B model, too big to share a 10 GB card with the image model). For a
scene with references the caption is an instruction paragraph that cites each
element by id at its first mention ("Marek <person_1> from <ref_image_0>"), then a
JSON table giving every element a box: [y_min, x_min, y_max, x_max] on a 0-1000
grid, plus the reference it comes from and a short description. The scene writer
already decides who is in frame, what they do and where, so this module writes
that caption itself and the upsampler is left out.

The caption format follows the system prompts in diffusers'
`modular_pipelines/flux3/prompt_upsampler.py` (the "t2i_bbox" and "i2i_bbox" modes).
"""

import json
import logging
import pathlib
import re
import threading
from typing import Any

from PIL import Image

from . import game_log
from .config import settings
from .image_backends import PAINTERLY_HERO_STYLE, ImageGenerator, SceneSubject

logger = logging.getLogger(__name__)

# The GPU does one image at a time: the pipeline's CPU-offload hooks are not safe
# to run concurrently (several portraits at once corrupt CUDA state), so callers
# queue on this lock.
_GPU_LOCK = threading.Lock()

# Video memory kept free when a model part moves onto the card. With diffusers'
# 3 GB, a 10 GB card sometimes keeps another part there while a 1280x960 scene is
# worked on, spills into system memory and takes 230 s instead of 80 s.
VRAM_RESERVE = "7GB"

CANVAS = 1000
# Where the figure sits inside a reference image: portraits are full-body figures
# on a plain background, object images a centred subject.
PORTRAIT_FIGURE = [40, 150, 990, 850]
OBJECT_FIGURE = [100, 100, 900, 900]
# The parts of the model repo the game uses; the root model.safetensors (a
# duplicate in BFL's own format) and the FP8/NVFP4 variants are skipped.
MODEL_FILES = ["*.json", "transformer/*", "text_encoder/*", "vae/*"]


# --- Captions (pure, no GPU) ----------------------------------------------------


def scene_caption(prompt: str, subjects: list[SceneSubject], style: str) -> str:
    """The structured caption for a scene: paragraph with cited ids, then the boxes."""
    text = " ".join(prompt.split())
    opener = f"Create a fantasy illustration in this style: {style}."
    if not subjects:
        return f"{opener} {text}"

    ids = subject_ids(subjects)
    uncited = []
    for subject, id_ in zip(subjects, ids, strict=True):
        tag = f"<{id_}>"
        if subject.reference is not None:
            tag += f" from <ref_image_{subject.reference}>"
        text, cited = cite(text, subject.name, tag)
        if not cited:
            action = f" {subject.action}" if subject.action else ""
            uncited.append(f"{subject.name} {tag}{action}")
    if uncited:
        text += f" In the frame: {'; '.join(uncited)}."
    with_refs = any(s.reference is not None for s in subjects)
    if with_refs:
        text += (
            " Each character taken from a reference image keeps the face, hair and "
            "clothing it has there."
        )

    boxes = layout_boxes(subjects)
    rows: list[dict[str, Any]] = []
    for subject, id_, box in zip(subjects, ids, boxes, strict=True):
        desc = _row_description(subject)
        if not with_refs:
            rows.append({"id": id_, "bbox": box, "desc": desc})
        elif subject.reference is None:
            rows.append(
                {
                    "id": id_,
                    "from": "target",
                    "src_bbox": None,
                    "tgt_bbox": box,
                    "desc": desc,
                }
            )
        else:
            rows.append(
                {
                    "id": id_,
                    "from": f"ref_image_{subject.reference}",
                    "src_bbox": OBJECT_FIGURE
                    if subject.kind == "object"
                    else PORTRAIT_FIGURE,
                    "tgt_bbox": box,
                    "desc": desc,
                }
            )
    return f"{opener} {text} {json.dumps(rows, ensure_ascii=False)}"


def portrait_caption(prompt: str, style: str, from_photo: bool) -> str:
    """The caption for a character portrait, from text or from a player's photo."""
    framing = (
        "a full-body or three-quarter view character portrait on a plain neutral "
        "background"
    )
    if from_photo:
        return (
            f"Create a fantasy character illustration in this style: {style}. Make "
            f"{framing} of the person from the first image, keeping their face, face "
            f"shape, skin tone and hairstyle recognizable. {' '.join(prompt.split())}"
        )
    return (
        f"Create a fantasy character illustration in this style: {style}. "
        f"{framing.capitalize()}: {' '.join(prompt.split())}"
    )


def subject_ids(subjects: list[SceneSubject]) -> list[str]:
    """person_N / object_N ids, numbered left to right as the upsampler numbers them."""
    boxes = layout_boxes(subjects)
    order = sorted(range(len(subjects)), key=lambda i: (boxes[i][1], boxes[i][0]))
    counts = {"character": 0, "object": 0}
    ids = [""] * len(subjects)
    for i in order:
        kind = subjects[i].kind
        counts[kind] += 1
        ids[i] = f"{'person' if kind == 'character' else 'object'}_{counts[kind]}"
    return ids


def layout_boxes(subjects: list[SceneSubject]) -> list[list[int]]:
    """Each subject's box, with a side-by-side default for any that has none."""
    n = len(subjects)
    boxes = []
    for i, subject in enumerate(subjects):
        if valid_box(subject.box):
            boxes.append(list(subject.box or []))
        else:
            left, right = round(i * CANVAS / n), round((i + 1) * CANVAS / n)
            boxes.append([150, left, CANVAS, right])
    return boxes


def valid_box(box: list[int] | None) -> bool:
    if not box or len(box) != 4:
        return False
    top, left, bottom, right = box
    return 0 <= top < bottom <= CANVAS and 0 <= left < right <= CANVAS


def cite(text: str, name: str, tag: str) -> tuple[str, bool]:
    """Insert `tag` after the first plain mention of `name` (or of its first word).

    A possessive ("Marek's net") is skipped, since "Marek <person_1>'s net" reads
    badly. Returns the text and whether a mention was found.
    """
    names = [name]
    first = name.split()[0] if name.split() else ""
    if first and first != name and len(first) >= 3:
        names.append(first)
    for candidate in names:
        for match in re.finditer(rf"\b{re.escape(candidate)}\b", text, re.IGNORECASE):
            if re.match(r"['’]s\b", text[match.end() :]):
                continue
            return f"{text[: match.end()]} {tag}{text[match.end() :]}", True
    return text, False


def _row_description(subject: SceneSubject) -> str:
    parts = [subject.name]
    if subject.description:
        parts.append(subject.description.strip().rstrip("."))
    desc = ", ".join(parts)
    if subject.action:
        desc += f"; {subject.action.strip().rstrip('.')}"
    if subject.reference is not None:
        desc += f"; looks exactly as in ref_image_{subject.reference}"
    return desc + "."


def _log_render(stage: str, prompt: str, references: int, **extra: object) -> None:
    """Record the exact prompt the pipeline is about to run.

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


# --- The backend ----------------------------------------------------------------


class Flux3KleinImageGenerator(ImageGenerator):
    """FLUX 3 Image Klein, step-distilled (16 steps), running on this machine.

    On CUDA the transformer and the Qwen3-VL text encoder are loaded in 4 bits
    (bitsandbytes NF4) with automatic CPU offload, which fits a 10 GB card.
    """

    GAME_ART_STYLE = PAINTERLY_HERO_STYLE
    cpu_offload_enabled = False

    def __init__(self):
        try:
            import torch
            from diffusers import Flux3DistilledAutoBlocks
            from diffusers.modular_pipelines import ComponentsManager
        except ImportError as e:
            raise ImportError(
                "FLUX 3 Image Klein needs the local image dependencies "
                "(diffusers>=0.43):\n  uv sync --group local-image\n"
                f"Error: {e}"
            ) from e

        logger.info(f"Initializing FLUX 3 Image Klein: {settings.FLUX3_MODEL}")
        self.device = self._get_device()
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        folder = _model_folder()

        # diffusers builds the modular pipeline classes dynamically, so their
        # methods are invisible to the type checker.
        blocks: Any = Flux3DistilledAutoBlocks()
        # Captions arrive already structured (see scene_caption), so the 9B
        # prompt upsampler is not loaded.
        blocks.sub_blocks.pop("prompt_upsampler")

        quantize = self.device == "cuda" and settings.FLUX3_QUANTIZATION == "nf4"
        manager: Any = None
        if self.device == "cuda" and (quantize or settings.IMAGE_ENABLE_CPU_OFFLOAD):
            manager: Any = ComponentsManager()
        self.pipe = blocks.init_pipeline(folder, components_manager=manager)
        if quantize:
            transformer, text_encoder = _load_nf4(folder)
            self.pipe.update_components(
                transformer=transformer, text_encoder=text_encoder
            )
        self.pipe.load_components(dtype={"vae": torch.float32, "default": dtype})
        if manager is None:
            self.pipe.to(self.device)
        else:
            # Once every part is loaded: adding one resets the reserve to the default.
            manager.enable_auto_cpu_offload(
                device="cuda", memory_reserve_margin=VRAM_RESERVE
            )
            self.cpu_offload_enabled = True
        logger.info(
            f"✓ FLUX 3 Image Klein ready on {self.device}"
            + (" (NF4, CPU offload)" if quantize else "")
        )

    def generate_character_image(
        self,
        prompt: str,
        output_path: pathlib.Path,
        reference_images: list[pathlib.Path] | None = None,
        art_style: str | None = None,
    ) -> pathlib.Path | None:
        try:
            refs = [
                Image.open(p).convert("RGB")
                for p in (reference_images or [])[:1]
                if pathlib.Path(p).exists()
            ]
            caption = portrait_caption(
                prompt, self._style_suffix(art_style), bool(refs)
            )
            width, height = (
                settings.IMAGE_PORTRAIT_WIDTH,
                settings.IMAGE_PORTRAIT_HEIGHT,
            )
            _log_render("portrait", caption, len(refs), output=output_path)
            return self._render(caption, refs, width, height, output_path)
        except Exception as e:  # noqa: BLE001 - a failed portrait must not end the game
            logger.exception(f"FLUX 3 portrait generation failed: {e}")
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
            refs, subjects = _load_references(reference_images or [], subjects or [])
            caption = scene_caption(prompt, subjects, self._style_suffix(art_style))
            width, height = settings.IMAGE_SCENE_WIDTH, settings.IMAGE_SCENE_HEIGHT
            _log_render("scene", caption, len(refs))
            return self._render(caption, refs, width, height, output_path)
        except Exception as e:  # noqa: BLE001 - a failed scene image must not end the game
            logger.exception(f"FLUX 3 scene generation failed: {e}")
            return None

    def _get_device(self) -> str:
        import torch

        if settings.IMAGE_DEVICE != "auto":
            return settings.IMAGE_DEVICE
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        logger.warning("No GPU detected, using CPU (will be very slow)")
        return "cpu"

    def _make_generator(self):
        import torch

        # With CPU offload the pipeline starts on the CPU, so its noise does too.
        generator = torch.Generator(
            device="cpu" if self.cpu_offload_enabled else self.device
        )
        generator.seed()  # a new one starts from the same seed every time
        return generator

    def _render(self, caption, refs, width, height, output_path) -> pathlib.Path:
        kwargs = {
            "prompt": caption,
            "height": height,
            "width": width,
            "num_inference_steps": settings.FLUX3_NUM_INFERENCE_STEPS,
            "generator": self._make_generator(),
            "output": "images",
        }
        if refs:
            kwargs["image"] = refs
        with _GPU_LOCK:
            image = self.pipe(**kwargs)[0]
        image.save(output_path)
        logger.info(f"✓ FLUX 3 Image Klein: saved {output_path}")
        return output_path


def _load_references(
    paths: list[pathlib.Path], subjects: list[SceneSubject]
) -> tuple[list["Image.Image"], list[SceneSubject]]:
    """Open the reference images that exist, renumbering subjects to match."""
    images, kept = [], {}
    for i, path in enumerate(paths):
        if pathlib.Path(path).exists():
            kept[i] = len(images)
            images.append(Image.open(path).convert("RGB"))
        else:
            logger.warning(f"Reference image not found: {path}")
    renumbered = [
        s.model_copy(update={"reference": kept.get(s.reference)})
        if s.reference is not None
        else s
        for s in subjects
    ]
    return images, renumbered


def _model_folder() -> str:
    """The local copy of the model, downloaded first if needed (it is gated)."""
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(
            settings.FLUX3_MODEL,
            allow_patterns=MODEL_FILES,
            token=settings.HUGGING_FACE_HUB_TOKEN or None,
            local_files_only=settings.IMAGE_HF_OFFLINE,
        )
    except Exception as e:
        hint = (
            " Set IMAGE_HF_OFFLINE=false once to download it (~19 GB), after "
            "accepting the licence on its Hugging Face page."
            if settings.IMAGE_HF_OFFLINE
            else ""
        )
        raise RuntimeError(
            f"FLUX 3 Image Klein ({settings.FLUX3_MODEL}) is not available: {e}.{hint}"
        ) from e


def _load_nf4(folder: str):
    """The transformer and text encoder in 4 bits (bitsandbytes NF4)."""
    import torch
    from diffusers import BitsAndBytesConfig as DiffusersBnb
    from diffusers import Flux3Transformer2DModel
    from transformers import BitsAndBytesConfig as TransformersBnb
    from transformers import Qwen3VLForConditionalGeneration

    base: Any = Flux3Transformer2DModel  # diffusers' import stubs blur its type

    class Flux3Transformer4bit(base):
        # The pipeline creates its latents in transformer.dtype, which a 4-bit
        # model reports as uint8 (its packed weights). It computes in bfloat16.
        @property
        def dtype(self):
            return torch.bfloat16

    nf4 = {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": torch.bfloat16,
    }
    logger.info("Loading FLUX 3 transformer and text encoder (NF4)...")
    transformer = Flux3Transformer4bit.from_pretrained(
        folder,
        subfolder="transformer",
        quantization_config=DiffusersBnb(**nf4),
        torch_dtype=torch.bfloat16,
    )
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        folder,
        subfolder="text_encoder",
        quantization_config=TransformersBnb(**nf4),
        dtype=torch.bfloat16,
    )
    return transformer, text_encoder

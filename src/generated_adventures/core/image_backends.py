"""Image generation backends for different providers."""

import io
import json
import logging
import pathlib
from abc import ABC, abstractmethod
from typing import Literal

from PIL import Image
from pydantic import BaseModel, Field

from .config import settings

logger = logging.getLogger(__name__)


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
            "Must be 'flux3-klein', 'http', or 'gemini'"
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

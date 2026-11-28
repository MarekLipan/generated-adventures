"""Application configuration management."""

import pathlib
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration settings."""

    # Where saves and generated media (portraits, scenes, narration) are kept.
    # A relative path resolves against the working directory.
    DATA_DIR: pathlib.Path = pathlib.Path("data")

    # Hugging Face token for downloading gated models (FLUX 3 Image Klein).
    HUGGING_FACE_HUB_TOKEN: str = ""

    # Required when LLM_PROVIDER, IMAGE_PROVIDER or TTS_PROVIDER is "gemini".
    GOOGLE_API_KEY: str = ""

    # ── Text LLM (story / scene generation) ─────────────────────────────────────
    # - "gemini":            Google Gemini API (requires GOOGLE_API_KEY). Default
    #                        model is the free-tier-friendly Gemini 3.1 Flash-Lite.
    # - "ollama" /
    #   "openai-compatible": any OpenAI-compatible endpoint (Ollama, llama.cpp
    #                        server, LM Studio) reached via LLM_BASE_URL.
    LLM_PROVIDER: Literal["gemini", "ollama", "openai-compatible"] = "gemini"
    # Model id for the chosen provider. For gemini, confirm the exact id in Google
    # AI Studio (it may carry a "-preview" suffix); for local, e.g.
    # "qwen2.5:14b-instruct" or "mistral-nemo:12b-instruct".
    LLM_MODEL: str = "gemini-3.1-flash-lite"
    # OpenAI-compatible endpoint settings (used for ollama / openai-compatible only).
    LLM_BASE_URL: str = "http://localhost:11434/v1"
    LLM_API_KEY: str = "ollama"

    # Image generation backend configuration
    # - "flux3-klein":     FREE, fully local. FLUX 3 Image Klein places each
    #                      referenced character in its own box, so scenes can have
    #                      depth and scale (see FLUX3_* below).
    # - "gemini":          Cloud API (requires GOOGLE_API_KEY), for machines without
    #                      a suitable GPU.
    # - "http":            Local image server (this app's image_server.py) that
    #                      keeps a model warm and runs generation over HTTP. The game
    #                      becomes a thin client — see IMAGE_SERVER_URL below.
    IMAGE_PROVIDER: Literal["flux3-klein", "gemini", "http"] = "flux3-klein"

    # Privacy guardrail: never upload reference images (including players' profile
    # photos) to a CLOUD image backend unless explicitly enabled. The local backend
    # (flux3-klein) runs on-device and is unaffected. When False (default), the
    # Gemini image backend generates text-to-image only and drops any reference
    # photos, so player photos never leave the machine by accident.
    ALLOW_CLOUD_IMAGE_UPLOAD: bool = False

    # Model id for IMAGE_PROVIDER="gemini". Preview ids are retired once a model
    # graduates (gemini-2.5-flash-image-preview now returns 404), so this lives in
    # config: a retirement is a one-line .env change, not a code change.
    GEMINI_IMAGE_MODEL: str = "gemini-2.5-flash-image"

    # Load the local image model from the on-disk Hugging Face cache only, without
    # contacting the Hub. True (default) once the model is downloaded: startup is
    # fully offline, and a transient Hub outage can't break the load. Set False
    # only when downloading the model for the first time.
    IMAGE_HF_OFFLINE: bool = True

    # Without 4-bit quantization (FLUX3_QUANTIZATION="none"), let a CUDA card
    # offload weights to the CPU when the model does not fit in VRAM. Slower, but
    # avoids running out of memory.
    IMAGE_ENABLE_CPU_OFFLOAD: bool = True

    # Device configuration (auto, cuda, mps, cpu)
    IMAGE_DEVICE: str = "auto"  # auto will choose mps for Mac, cuda for NVIDIA

    # FLUX 3 Image Klein (IMAGE_PROVIDER="flux3-klein"): a 5.6B model that places up
    # to 10 reference characters where the scene asks, from a caption that names
    # each one and gives it a box. The repo is gated: accept the licence on its
    # Hugging Face page once. Only the transformer, text encoder and VAE are
    # downloaded (~19 GB); the optional 9B prompt upsampler is not used, because the
    # scene's shot (core/shots.py) already supplies the boxes.
    FLUX3_MODEL: str = "black-forest-labs/flux-3-image-klein"
    # The step-distilled model is trained for 16 steps.
    FLUX3_NUM_INFERENCE_STEPS: int = 16
    # On CUDA, "nf4" loads the transformer and text encoder in 4 bits
    # (bitsandbytes), which fits a 10 GB card: ~7 GB reserved, ~80 s per 1280x960
    # scene with three references on an RTX 3080. "none" loads bf16 (needs ~31 GB
    # without offload). Other devices always load bf16.
    FLUX3_QUANTIZATION: Literal["none", "nf4"] = "nf4"

    # Maximum reference portraits fed into a single scene render. More references
    # cost time and memory; they are chosen best-first (party heroes, then NPCs,
    # then objects), and a character past the cap is drawn from its description.
    IMAGE_MAX_SCENE_REFERENCES: int = 3

    # Output resolution as (width, height); must stay divisible by 16. The shot
    # boxes in core/shots.py are laid out for the 4:3 scene.
    IMAGE_SCENE_WIDTH: int = 1280
    IMAGE_SCENE_HEIGHT: int = 960
    IMAGE_PORTRAIT_WIDTH: int = 768
    IMAGE_PORTRAIT_HEIGHT: int = 1024

    # ── Local image server (image_server.py) ──────────────────────────────────
    # The server loads the local backend (flux3-klein) once, keeps it warm,
    # and serves generation over HTTP. Run it with:
    #     uv run adventures-image-server
    # The server reads IMAGE_PROVIDER to decide which local backend to host, so set
    # that to e.g. "flux3-klein" IN THE SERVER's environment, and "http" in the CLIENT
    # (game) environment.
    #
    # Bind address for the server. 0.0.0.0 = listen on all interfaces so other
    # devices on the same wifi/LAN can reach it; 127.0.0.1 = this machine only.
    IMAGE_SERVER_HOST: str = "0.0.0.0"
    IMAGE_SERVER_PORT: int = 8000
    # Optional shared secret. If set, the server requires header "X-API-Key: <value>"
    # and the client sends it. Leave empty to disable auth (fine on a trusted LAN).
    IMAGE_SERVER_API_KEY: str = ""

    # Client (IMAGE_PROVIDER="http") — base URL of the running image server.
    # Same machine: http://127.0.0.1:8000. From a laptop on the same wifi, point this
    # at the server machine, e.g. http://192.168.1.42:8000 or http://my-desktop.local:8000
    IMAGE_SERVER_URL: str = "http://127.0.0.1:8000"
    # Per-request timeout (seconds). Generous: covers model warmup + queued requests.
    IMAGE_SERVER_TIMEOUT: float = 300.0

    # ── Text-to-speech (scene narration) ────────────────────────────────────────
    # - "kokoro": FREE, fully local. Kokoro-82M via onnxruntime on CPU (~5x realtime).
    #             Runs off the GPU so it doesn't contend with local image generation.
    # - "gemini": Cloud API (requires GOOGLE_API_KEY). Expressive, but paid/online.
    # - "none":   Disable narration entirely.
    TTS_PROVIDER: Literal["kokoro", "gemini", "none"] = "kokoro"

    # Kokoro (local) settings. Model files are downloaded once into models/kokoro/
    # (see README). Paths are relative to the project root by default.
    KOKORO_MODEL_PATH: str = "models/kokoro/kokoro-v1.0.onnx"
    KOKORO_VOICES_PATH: str = "models/kokoro/voices-v1.0.bin"
    # Narrator voice. British male "bm_lewis" is the game's default DM voice.
    # Other options include bm_george, am_michael, am_adam, af_heart, bf_emma.
    KOKORO_VOICE: str = "bm_lewis"
    # Language code passed to the phonemizer; match the voice's region
    # (en-gb for British voices, en-us for American).
    KOKORO_LANG: str = "en-gb"
    # Playback speed multiplier (1.0 = natural). Slightly <1 reads more
    # deliberately — 0.92 gives a measured, engaged storyteller pace for the DM.
    KOKORO_SPEED: float = 0.92

    # Gemini TTS voice name (used only when TTS_PROVIDER="gemini").
    GEMINI_TTS_VOICE: str = "Algieba"

    # Default genre for the "Generate New Scenario" picker. One of the keys in
    # core.prompts.SCENARIO_THEMES ("classic_fantasy", "dark_fantasy",
    # "mystery_intrigue", "any"). Defaults to classic sword-and-sorcery fantasy;
    # pick "any" in the UI for maximal variety on a given generation.
    SCENARIO_DEFAULT_THEME: str = "classic_fantasy"

    # Default stakes/scale for the scenario picker: one of core.prompts.SCENARIO_SCALES
    # ("grounded", "heroic", "epic", "any"). Defaults to grounded/local — aspiring
    # adventurers on human-sized problems — so not every adventure is world-ending;
    # pick a bigger scale (or "any") in the UI per generation.
    SCENARIO_DEFAULT_SCALE: str = "grounded"

    # Debug view of the story knowledge graph (docs/knowledge-graph.md): a "Story
    # graph" button on the adventure page and the /debug/graph pages. It shows the
    # hidden plot, so it's for development and demos only; off, neither exists.
    STORY_GRAPH_DEBUG: bool = False

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


settings = Settings()

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(slots=True)
class AudioConfig:
    realtime_rate: int = 24000
    realtime_channels: int = 1
    local_chunk_size: int = 1024
    unreal_sample_rate: int = 48000
    unreal_channels: int = 2
    unreal_format: str = "float32"
    vad_rms_threshold: int = 180
    vad_peak_threshold: int = 700
    vad_peak_min_rms: int = 80
    vad_start_ms: int = 120
    vad_min_speech_ms: int = 240
    vad_cooldown_ms: int = 450
    vad_silence_ms: int = 700
    vad_preroll_ms: int = 450
    assistant_input_buffer_enabled: bool = True
    assistant_input_buffer_max_ms: int = 2500
    assistant_input_buffer_audio_ms: int = 4000
    assistant_input_preroll_ms: int = 300
    assistant_input_rms_threshold: int = 360
    assistant_input_peak_threshold: int = 1200
    assistant_output_stale_timeout_ms: int = 5000


@dataclass(slots=True)
class WebSocketBridgeConfig:
    host: str = "0.0.0.0"
    port: int = 39065
    discovery_host: str = "0.0.0.0"
    discovery_port: int = 39066
    discovery_request: bytes = b"POC_03_UNREAL_WS_DISCOVER"
    record_audio: bool = True
    recordings_dir: str = "recordings"

    @property
    def discovery_response(self) -> bytes:
        return f"POC_03_UNREAL_WS_HERE|{self.port}".encode("utf-8")


@dataclass(slots=True)
class GeminiLiveConfig:
    api_key: str
    model: str = "gemini-2.5-flash-native-audio-preview-12-2025"
    voice: str | None = "Kore"
    system_prompt: str | None = None
    transcription_prompt: str | None = None
    input_audio_rate: int = 24000
    enable_source_search_tool: bool = True
    enable_unreal_event_tool: bool = True
    enable_bb84_eject_tool: bool = True
    output_audio_idle_timeout_seconds: float = 2.5


@dataclass(slots=True)
class SourceConfig:
    paths: list[str]
    max_chars_per_file: int = 20000
    max_total_chars: int = 80000
    search_backend: str = "auto"
    search_timeout_seconds: float = 6.0
    gemini_file_search_store_name: str | None = None
    gemini_file_search_model: str = "gemini-3.5-flash"
    gemini_embedding_model: str = "models/gemini-embedding-2"
    local_embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    local_model_cache_dir: str = ".model_cache"
    embedding_batch_size: int = 8
    cache_dir: str = ".source_index"
    max_search_results: int = 4
    max_result_chars: int = 1200


@dataclass(slots=True)
class AgentContextConfig:
    enabled: bool = True
    send_silent_updates: bool = False
    inject_on_user_turn: bool = True
    autonomous_response_enabled: bool = True
    autonomous_score_threshold: int = 4
    autonomous_cooldown_seconds: float = 10.0
    repeated_failure_window_seconds: float = 45.0
    repeated_failure_threshold: int = 2
    max_context_chars: int = 6000


@dataclass(slots=True)
class AppConfig:
    ai_provider: str
    transport_mode: str
    audio: AudioConfig
    bridge: WebSocketBridgeConfig
    gemini: GeminiLiveConfig
    sources: SourceConfig
    agent_context: AgentContextConfig

    @classmethod
    def from_env(
        cls,
        *,
        ai_provider: str | None = None,
        source_files: list[str] | None = None,
    ) -> "AppConfig":
        load_dotenv()

        provider = (ai_provider or os.getenv("AI_PROVIDER", "gemini")).strip().lower()
        if provider in ("google", "gemini_live"):
            provider = "gemini"
        if provider != "gemini":
            raise RuntimeError("AI_PROVIDER invalido. Use 'gemini'.")

        gemini_api_key = (
            os.getenv("GEMINI_API_KEY", "").strip()
            or os.getenv("gemini_api_key", "").strip()
            or os.getenv("GOOGLE_API_KEY", "").strip()
        )

        if not gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY nao encontrado no .env "
                "(tambem aceito gemini_api_key ou GOOGLE_API_KEY)."
            )

        default_system_prompt = _agent_instructions()

        return cls(
            ai_provider=provider,
            transport_mode=os.getenv("TRANSPORT_MODE", "websocket").strip().lower(),
            audio=AudioConfig(
                realtime_rate=int(os.getenv("REALTIME_AUDIO_RATE", "24000")),
                realtime_channels=int(os.getenv("REALTIME_AUDIO_CHANNELS", "1")),
                local_chunk_size=int(os.getenv("AUDIO_CHUNK_SIZE", "1024")),
                unreal_sample_rate=int(os.getenv("UNREAL_AUDIO_RATE", "48000")),
                unreal_channels=int(os.getenv("UNREAL_AUDIO_CHANNELS", "2")),
                unreal_format=os.getenv("UNREAL_AUDIO_FORMAT", "float32").strip(),
                vad_rms_threshold=int(os.getenv("VAD_RMS_THRESHOLD", "180")),
                vad_peak_threshold=int(os.getenv("VAD_PEAK_THRESHOLD", "700")),
                vad_peak_min_rms=int(os.getenv("VAD_PEAK_MIN_RMS", "80")),
                vad_start_ms=int(os.getenv("VAD_START_MS", "120")),
                vad_min_speech_ms=int(os.getenv("VAD_MIN_SPEECH_MS", "240")),
                vad_cooldown_ms=int(os.getenv("VAD_COOLDOWN_MS", "450")),
                vad_silence_ms=int(os.getenv("VAD_SILENCE_MS", "700")),
                vad_preroll_ms=int(os.getenv("VAD_PREROLL_MS", "450")),
                assistant_input_buffer_enabled=os.getenv(
                    "ASSISTANT_INPUT_BUFFER_ENABLED", "true"
                ).strip().lower()
                in ("1", "true", "yes", "sim"),
                assistant_input_buffer_max_ms=int(
                    os.getenv("ASSISTANT_INPUT_BUFFER_MAX_MS", "2500")
                ),
                assistant_input_buffer_audio_ms=int(
                    os.getenv("ASSISTANT_INPUT_BUFFER_AUDIO_MS", "4000")
                ),
                assistant_input_preroll_ms=int(
                    os.getenv("ASSISTANT_INPUT_PREROLL_MS", "300")
                ),
                assistant_input_rms_threshold=int(
                    os.getenv("ASSISTANT_INPUT_RMS_THRESHOLD", "360")
                ),
                assistant_input_peak_threshold=int(
                    os.getenv("ASSISTANT_INPUT_PEAK_THRESHOLD", "1200")
                ),
                assistant_output_stale_timeout_ms=int(
                    os.getenv("ASSISTANT_OUTPUT_STALE_TIMEOUT_MS", "5000")
                ),
            ),
            bridge=WebSocketBridgeConfig(
                host=os.getenv("BRIDGE_HOST", "0.0.0.0").strip(),
                port=int(os.getenv("BRIDGE_PORT", "39065")),
                discovery_host=os.getenv("DISCOVERY_HOST", "0.0.0.0").strip(),
                discovery_port=int(os.getenv("DISCOVERY_PORT", "39066")),
                record_audio=os.getenv("RECORD_AUDIO", "true").strip().lower()
                in ("1", "true", "yes", "sim"),
                recordings_dir=os.getenv("RECORDINGS_DIR", "recordings").strip(),
            ),
            gemini=GeminiLiveConfig(
                api_key=gemini_api_key,
                model=os.getenv(
                    "GEMINI_LIVE_MODEL",
                    "gemini-2.5-flash-native-audio-preview-12-2025",
                ).strip(),
                voice=os.getenv("GEMINI_LIVE_VOICE", "Kore").strip() or None,
                system_prompt=_prompt_override(
                    "GEMINI_LIVE_SYSTEM_PROMPT",
                    default_system_prompt,
                ),
                transcription_prompt=_transcription_prompt_from_path(
                    "GEMINI_TRANSCRIPTION_PROMPT_PATH"
                ),
                input_audio_rate=int(os.getenv("GEMINI_INPUT_AUDIO_RATE", "24000")),
                enable_source_search_tool=os.getenv(
                    "ENABLE_SOURCE_SEARCH_TOOL", "true"
                ).strip().lower()
                in ("1", "true", "yes", "sim"),
                enable_unreal_event_tool=os.getenv(
                    "ENABLE_UNREAL_EVENT_TOOL", "true"
                ).strip().lower()
                in ("1", "true", "yes", "sim"),
                enable_bb84_eject_tool=os.getenv(
                    "ENABLE_BB84_EJECT_TOOL", "true"
                ).strip().lower()
                in ("1", "true", "yes", "sim"),
                output_audio_idle_timeout_seconds=float(
                    os.getenv("GEMINI_OUTPUT_AUDIO_IDLE_TIMEOUT_SECONDS", "2.5")
                ),
            ),
            sources=SourceConfig(
                paths=source_files or [],
                max_chars_per_file=int(os.getenv("SOURCE_MAX_CHARS_PER_FILE", "20000")),
                max_total_chars=int(os.getenv("SOURCE_MAX_TOTAL_CHARS", "80000")),
                search_backend=os.getenv("SOURCE_SEARCH_BACKEND", "auto").strip().lower(),
                search_timeout_seconds=float(
                    os.getenv("SOURCE_SEARCH_TIMEOUT_SECONDS", "6")
                ),
                gemini_file_search_store_name=os.getenv(
                    "GEMINI_FILE_SEARCH_STORE_NAME", ""
                ).strip()
                or None,
                gemini_file_search_model=os.getenv(
                    "GEMINI_FILE_SEARCH_MODEL", "gemini-3.5-flash"
                ).strip(),
                gemini_embedding_model=os.getenv(
                    "GEMINI_FILE_SEARCH_EMBEDDING_MODEL",
                    "models/gemini-embedding-2",
                ).strip(),
                local_embedding_model=os.getenv(
                    "SOURCE_LOCAL_EMBEDDING_MODEL",
                    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                ).strip(),
                local_model_cache_dir=os.getenv(
                    "SOURCE_LOCAL_MODEL_CACHE_DIR",
                    ".model_cache",
                ).strip(),
                embedding_batch_size=int(os.getenv("SOURCE_EMBEDDING_BATCH_SIZE", "8")),
                cache_dir=os.getenv("SOURCE_CACHE_DIR", ".source_index").strip(),
                max_search_results=int(os.getenv("SOURCE_MAX_SEARCH_RESULTS", "4")),
                max_result_chars=int(os.getenv("SOURCE_MAX_RESULT_CHARS", "1200")),
            ),
            agent_context=AgentContextConfig(
                enabled=os.getenv("AGENT_CONTEXT_ENABLED", "true").strip().lower()
                in ("1", "true", "yes", "sim"),
                send_silent_updates=os.getenv(
                    "AGENT_CONTEXT_SEND_SILENT_UPDATES",
                    "false",
                ).strip().lower()
                in ("1", "true", "yes", "sim"),
                inject_on_user_turn=os.getenv(
                    "AGENT_CONTEXT_INJECT_ON_USER_TURN",
                    "true",
                ).strip().lower()
                in ("1", "true", "yes", "sim"),
                autonomous_response_enabled=os.getenv(
                    "AGENT_CONTEXT_AUTONOMOUS_RESPONSE_ENABLED",
                    "true",
                ).strip().lower()
                in ("1", "true", "yes", "sim"),
                autonomous_score_threshold=int(
                    os.getenv("AGENT_CONTEXT_AUTONOMOUS_SCORE_THRESHOLD", "4")
                ),
                autonomous_cooldown_seconds=float(
                    os.getenv("AGENT_CONTEXT_AUTONOMOUS_COOLDOWN_SECONDS", "10")
                ),
                repeated_failure_window_seconds=float(
                    os.getenv("AGENT_CONTEXT_REPEATED_FAILURE_WINDOW_SECONDS", "45")
                ),
                repeated_failure_threshold=int(
                    os.getenv("AGENT_CONTEXT_REPEATED_FAILURE_THRESHOLD", "2")
                ),
                max_context_chars=int(os.getenv("AGENT_CONTEXT_MAX_CHARS", "6000")),
            ),
        )


def _transcription_prompt_from_path(provider_specific_key: str) -> str | None:
    prompt_path = (
        os.getenv(provider_specific_key, "").strip()
        or os.getenv("TRANSCRIPTION_PROMPT_PATH", "transcription_prompt.txt").strip()
    )
    if not prompt_path:
        return None

    path = Path(prompt_path).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        raise RuntimeError(f"Arquivo de prompt de transcricao nao encontrado: {path}")

    prompt = path.read_text(encoding="utf-8").strip()
    return prompt or None


def _agent_instructions() -> str | None:
    parts = [
        _read_prompt_path("AGENT_PROMPT_PATH", "quinn_prompt.txt"),
        _read_prompt_path("GUARDRAILS_PROMPT_PATH", "quinn_guardrails.txt"),
    ]
    text = "\n\n".join(part for part in parts if part)
    return text or None


def _prompt_override(env_key: str, default_prompt: str | None) -> str | None:
    override = os.getenv(env_key, "").strip()
    return override or default_prompt


def _read_prompt_path(env_key: str, default_path: str | None = None) -> str | None:
    prompt_path = os.getenv(env_key, default_path or "").strip()
    if not prompt_path:
        return None

    path = Path(prompt_path).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        raise RuntimeError(f"Arquivo de prompt nao encontrado ({env_key}): {path}")

    prompt = path.read_text(encoding="utf-8").strip()
    return prompt or None

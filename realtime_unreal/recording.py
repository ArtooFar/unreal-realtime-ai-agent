from __future__ import annotations

import shutil
import wave
from datetime import datetime
from pathlib import Path


class AudioSessionRecorder:
    """Writes bridge audio as WAV files grouped by process session."""

    def __init__(
        self,
        root_dir: Path,
        *,
        session_dir: Path | None = None,
        input_sample_rate: int,
        input_channels: int,
        output_sample_rate: int,
        output_channels: int,
        enabled: bool = True,
    ):
        self.enabled = enabled
        self.root_dir = root_dir
        self.configured_session_dir = session_dir
        self.input_sample_rate = input_sample_rate
        self.input_channels = input_channels
        self.output_sample_rate = output_sample_rate
        self.output_channels = output_channels

        self.session_dir: Path | None = None
        self.audio_dir: Path | None = None
        self.latest_dir: Path | None = None
        self._input_full = None
        self._output_full = None
        self._input_segment = bytearray()
        self._output_segment = bytearray()
        self._input_index = 0
        self._output_index = 0

    def start(self) -> None:
        if not self.enabled:
            return

        if self.configured_session_dir is not None:
            self.session_dir = self.configured_session_dir
            self.audio_dir = self.session_dir / "audio"
            self.latest_dir = self.session_dir
        else:
            stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            self.session_dir = self.root_dir / "sessions" / stamp
            self.audio_dir = self.session_dir
            self.latest_dir = self.root_dir

        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.audio_dir.mkdir(parents=True, exist_ok=True)

        self._input_full = self._open_wave(
            self.audio_dir / "input_full.wav",
            self.input_sample_rate,
            self.input_channels,
        )
        self._output_full = self._open_wave(
            self.audio_dir / "output_full.wav",
            self.output_sample_rate,
            self.output_channels,
        )

    def start_input_segment(self) -> None:
        if self.enabled:
            self._input_segment = bytearray()

    def write_input(self, pcm16: bytes) -> None:
        if not self.enabled or not pcm16:
            return
        if self._input_full is not None:
            self._input_full.writeframes(pcm16)
        self._input_segment.extend(pcm16)

    def end_input_segment(self) -> None:
        if not self.enabled or not self._input_segment:
            return

        self._input_index += 1
        segment_path = self._session_file(f"input_{self._input_index:04d}.wav")
        self._write_wave(
            segment_path,
            bytes(self._input_segment),
            self.input_sample_rate,
            self.input_channels,
        )
        self._copy_latest(segment_path, "latest_input.wav")
        self._copy_latest(segment_path, "latest.wav")
        self._input_segment = bytearray()

    def start_output_segment(self) -> None:
        if self.enabled:
            self._output_segment = bytearray()

    def write_output(self, pcm16: bytes) -> None:
        if not self.enabled or not pcm16:
            return
        if self._output_full is not None:
            self._output_full.writeframes(pcm16)
        self._output_segment.extend(pcm16)

    def end_output_segment(self) -> None:
        if not self.enabled or not self._output_segment:
            return

        self._output_index += 1
        segment_path = self._session_file(f"output_{self._output_index:04d}.wav")
        self._write_wave(
            segment_path,
            bytes(self._output_segment),
            self.output_sample_rate,
            self.output_channels,
        )
        self._copy_latest(segment_path, "latest_output.wav")
        self._copy_latest(segment_path, "latest.wav")
        self._output_segment = bytearray()

    def close(self) -> None:
        if not self.enabled:
            return

        self.end_input_segment()
        self.end_output_segment()

        if self._input_full is not None:
            self._input_full.close()
            self._input_full = None
        if self._output_full is not None:
            self._output_full.close()
            self._output_full = None

    def _session_file(self, filename: str) -> Path:
        if self.audio_dir is None:
            raise RuntimeError("AudioSessionRecorder.start() precisa ser chamado antes de gravar.")
        return self.audio_dir / filename

    def _copy_latest(self, source: Path, filename: str) -> None:
        if self.latest_dir is None:
            raise RuntimeError("AudioSessionRecorder.start() precisa ser chamado antes de gravar.")
        self.latest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, self.latest_dir / filename)

    @staticmethod
    def _open_wave(path: Path, sample_rate: int, channels: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        wav = wave.open(str(path), "wb")
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        return wav

    def _write_wave(self, path: Path, pcm16: bytes, sample_rate: int, channels: int) -> None:
        with self._open_wave(path, sample_rate, channels) as wav:
            wav.writeframes(pcm16)

from __future__ import annotations

import struct


class StatefulPcm16Converter:
    """Converte chunks da Unreal para PCM16 mono 24 kHz.

    O teste atual da Unreal envia float32 little-endian, 48 kHz, stereo.
    A Realtime API recebe audio/pcm PCM16 mono a 24 kHz.
    """

    def __init__(self, output_rate: int = 24000):
        self.output_rate = output_rate
        self._pending = b""
        self._resample_pos = 0.0

    def reset(self) -> None:
        self._pending = b""
        self._resample_pos = 0.0

    def convert(
        self,
        chunk: bytes,
        *,
        sample_rate: int,
        channels: int,
        audio_format: str,
    ) -> bytes:
        audio_format = audio_format.lower()
        if channels < 1:
            raise ValueError("channels precisa ser >= 1")

        if audio_format in ("pcm16", "int16") and sample_rate == self.output_rate and channels == 1:
            return chunk

        if audio_format == "float32":
            mono = self._float32_to_mono(chunk, channels)
        elif audio_format in ("pcm16", "int16"):
            mono = self._pcm16_to_mono(chunk, channels)
        else:
            raise ValueError(f"Formato de audio nao suportado: {audio_format}")

        if sample_rate != self.output_rate:
            mono = self._resample_nearest(mono, sample_rate, self.output_rate)

        return self._mono_float_to_pcm16(mono)

    def _float32_to_mono(self, chunk: bytes, channels: int) -> list[float]:
        sample_width = 4
        frame_size = sample_width * channels
        data = self._take_complete_frames(chunk, frame_size)
        if not data:
            return []

        sample_count = len(data) // sample_width
        samples = struct.unpack("<" + "f" * sample_count, data)
        return self._average_channels(samples, channels)

    def _pcm16_to_mono(self, chunk: bytes, channels: int) -> list[float]:
        sample_width = 2
        frame_size = sample_width * channels
        data = self._take_complete_frames(chunk, frame_size)
        if not data:
            return []

        sample_count = len(data) // sample_width
        samples = struct.unpack("<" + "h" * sample_count, data)
        mono_i16 = self._average_channels(samples, channels)
        return [sample / 32768.0 for sample in mono_i16]

    def _take_complete_frames(self, chunk: bytes, frame_size: int) -> bytes:
        data = self._pending + chunk
        complete_len = len(data) - (len(data) % frame_size)
        self._pending = data[complete_len:]
        return data[:complete_len]

    @staticmethod
    def _average_channels(samples, channels: int) -> list[float]:
        if channels == 1:
            return list(samples)

        mono: list[float] = []
        for offset in range(0, len(samples), channels):
            frame = samples[offset : offset + channels]
            mono.append(sum(frame) / channels)
        return mono

    def _resample_nearest(
        self,
        samples: list[float],
        input_rate: int,
        output_rate: int,
    ) -> list[float]:
        if not samples:
            return []

        step = input_rate / output_rate
        pos = self._resample_pos
        output: list[float] = []

        while pos < len(samples):
            output.append(samples[int(pos)])
            pos += step

        self._resample_pos = pos - len(samples)
        return output

    @staticmethod
    def _mono_float_to_pcm16(samples: list[float]) -> bytes:
        pcm = bytearray()
        for sample in samples:
            sample = max(-1.0, min(1.0, float(sample)))
            pcm += struct.pack("<h", int(sample * 32767))
        return bytes(pcm)

from __future__ import annotations

import asyncio
import tempfile
import wave
from pathlib import Path

import winsound


class SpeechWorker:
    """Background local TTS worker: Kokoro primary, Piper fallback."""

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        self._kokoro = None
        self._piper = None
        self._backend: str | None = None
        self._queue: asyncio.Queue[str] = asyncio.Queue(maxsize=1)
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        await asyncio.to_thread(self._load_voice)
        self._task = asyncio.create_task(self._run())

    def _load_voice(self) -> None:
        try:
            import torch
            from kokoro import KPipeline

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._kokoro = KPipeline(lang_code="b", device=device)
            self._backend = "kokoro"
            print(f"[VOICE] Kokoro loaded (bf_emma, {device})", flush=True)
        except Exception as exc:
            print(f"[VOICE] Kokoro initialization failed: {exc}", flush=True)
            self._load_piper()

    def _load_piper(self) -> None:
        try:
            from piper_tts import PiperVoice

            self._piper = PiperVoice.load(str(self.model_path))
            self._backend = "piper"
            print("[VOICE] Piper loaded as fallback", flush=True)
        except Exception as exc:
            self._backend = None
            print(f"[VOICE] Piper unavailable: {exc}", flush=True)

    def speak(self, text: str) -> None:
        text = text.strip()
        if not text:
            return

        if self._queue.full():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except asyncio.QueueEmpty:
                pass

        self._queue.put_nowait(text)

    async def _run(self) -> None:
        while True:
            text = await self._queue.get()
            try:
                await asyncio.to_thread(self._synthesize_and_play, text)
            except Exception as exc:
                print(f"[VOICE] Speech failed: {exc}", flush=True)
            finally:
                self._queue.task_done()

    def _synthesize_and_play(self, text: str) -> None:
        if self._backend == "kokoro":
            try:
                self._synthesize_kokoro(text)
                return
            except Exception as exc:
                print(f"[VOICE] Kokoro synthesis failed: {exc}", flush=True)
                self._load_piper()

        if self._backend == "piper" and self._piper is not None:
            self._synthesize_piper(text)

    def _synthesize_kokoro(self, text: str) -> None:
        import numpy as np
        import soundfile as sf

        chunks = [
            audio
            for _, _, audio in self._kokoro(
                text, voice="bf_emma", speed=1.0
            )
        ]
        if not chunks:
            return

        audio = np.concatenate(chunks)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = Path(tmp.name)

        try:
            sf.write(str(wav_path), audio, 24000)
            winsound.PlaySound(str(wav_path), winsound.SND_FILENAME)
        finally:
            wav_path.unlink(missing_ok=True)

    def _synthesize_piper(self, text: str) -> None:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = Path(tmp.name)

        try:
            with wave.open(str(wav_path), "wb") as wav_file:
                self._piper.synthesize_wav(text, wav_file)
            winsound.PlaySound(str(wav_path), winsound.SND_FILENAME)
        finally:
            wav_path.unlink(missing_ok=True)

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

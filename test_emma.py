import time
import numpy as np
import soundfile as sf
import winsound
import torch
from kokoro import KPipeline

TEXT = (
    "Good evening, driver. "
    "You're approaching the next braking zone. "
    "Brake a little earlier, release smoothly, "
    "and focus on a clean exit."
)

print("CUDA:", torch.cuda.is_available())
print("Loading Kokoro...")
start = time.time()

pipeline = KPipeline(lang_code="b", device="cuda")

print(f"Pipeline loaded in {time.time() - start:.1f}s")
print("Generating Emma's voice...")

chunks = []
for _, _, audio in pipeline(TEXT, voice="bf_emma", speed=1.0):
    if audio is not None:
        chunks.append(audio.cpu().numpy())

if not chunks:
    raise RuntimeError("Kokoro generated no audio.")

audio = np.concatenate(chunks)
sf.write("emma_test.wav", audio, 24000)

print("Saved emma_test.wav")
winsound.PlaySound("emma_test.wav", winsound.SND_FILENAME)

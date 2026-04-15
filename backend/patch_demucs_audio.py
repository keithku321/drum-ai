"""Patch demucs/audio.py save_audio to use soundfile directly.

torchcodec 0.4 is incompatible with PyTorch 2.11, so torchaudio.save()
(which routes to save_with_torchcodec) crashes. soundfile has no FFmpeg
dependency and writes WAV natively.
"""
from pathlib import Path
import re
import shutil

p = Path("/usr/local/lib/python3.11/site-packages/demucs/audio.py")
src = p.read_text()

backup = p.with_suffix(".py.bak")
if not backup.exists():
    shutil.copy2(p, backup)
    print(f"Backed up original → {backup}")

# Replace the ta.save(...) call with a soundfile-based writer.
# The existing block looks like:
#   ta.save(str(path), wav, sample_rate=samplerate,
#           encoding=encoding, bits_per_sample=bits_per_sample)
#
# We replace it with a call to a helper we inject at the top of the file.
inject_helper = '''
def _sf_save(path, wav, samplerate, encoding=None, bits_per_sample=None):
    """soundfile-based replacement for torchaudio.save to bypass torchcodec."""
    import numpy as np
    import soundfile as sf
    arr = wav.detach().cpu().numpy() if hasattr(wav, "detach") else np.asarray(wav)
    # demucs wav is (channels, samples); soundfile wants (samples, channels)
    if arr.ndim == 2 and arr.shape[0] < arr.shape[1]:
        arr = arr.T
    subtype = "PCM_16"
    if encoding == "PCM_F" or (bits_per_sample == 32):
        subtype = "FLOAT"
    elif bits_per_sample == 24:
        subtype = "PCM_24"
    elif bits_per_sample == 16:
        subtype = "PCM_16"
    sf.write(str(path), arr, int(samplerate), subtype=subtype)
'''

if "_sf_save" not in src:
    # Inject helper after the imports block
    src = re.sub(r"(from __future__ import[^\n]*\n)", r"\1" + inject_helper, src, count=1)
    if "_sf_save" not in src:
        # Fallback: prepend to file
        src = inject_helper + "\n" + src

# Replace the ta.save(...) call
pattern = re.compile(
    r"ta\.save\(\s*str\(path\),\s*wav,\s*sample_rate=samplerate,"
    r"[^\)]*?\)",
    re.DOTALL,
)
new_src, n = pattern.subn(
    "_sf_save(str(path), wav, samplerate, encoding=encoding, bits_per_sample=bits_per_sample)",
    src,
)

if n == 0:
    print("WARNING: Could not locate ta.save(...) call. Dumping region around save_audio:")
    idx = src.find("def save_audio")
    print(src[idx:idx + 1500])
else:
    p.write_text(new_src)
    print(f"Patched {n} ta.save() call(s) in {p}")

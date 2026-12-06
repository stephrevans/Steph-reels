"""AI voiceover draft for this reel (Kokoro, free local voice) + captions timed to it.
Model files: github.com/thewh1teagle/kokoro-onnx releases (model-files-v1.0).
Usage: python3 voiceover.py <model dir> af_heart  -> vo_af_heart.wav, captions.json
"""
import sys, json, numpy as np, soundfile as sf
from kokoro_onnx import Kokoro
k = Kokoro(sys.argv[1] + "/kokoro-v1.0.onnx", sys.argv[1] + "/voices-v1.0.bin")
voice = sys.argv[2]
# (line start, [(spoken phrase, caption or None)])
LINES = [
 (0.2, [("Ridiculously easy way to get new patients for your med spa.", None)]),
 (3.6, [("One tox patient", "one tox patient"), ("sells the next one.", "sells the next one")]),
 (6.4, [("Her coworkers notice.", "her coworkers notice"), ("Her group chat asks.", "her group chat asks"),
        ("Within weeks,", "within weeks"), ("her neighbors are booking.", "her neighbors are booking")]),
 (13.2, [("But most spas spread their ad budget", "most spas spread their budget"), ("across the whole city,", "across the whole city"),
         ("when her circle lives close by.", "her circle lives close by")]),
 (20.2, [("So duplicate your best ad,", "duplicate your best ad"), ("and set the location radius", "set the location radius"),
         ("to one mile around your spa.", "to 1 mile around your spa")]),
 (28.0, [("Her office. Her gym. Her street.", "her office. her gym. her street.")]),
 (30.2, [("Same ad.", "same ad."), ("Tiny radius.", "tiny radius.")]),
 (34.0, [("Own a med spa?", None), ("Comment radius,", None), ("and I'll send you the setup.", None)]),
]
SR = 24000; out = np.zeros(int(38 * SR)); caps = []
for start, phrases in LINES:
    t = start
    for text, cap in phrases:
        a, _ = k.create(text, voice=voice, speed=1.1, lang="en-us")
        nz = np.where(np.abs(a) > 0.01)[0]; a = a[max(nz[0]-150, 0): nz[-1]+600]
        i = int(t * SR); out[i:i+len(a)] += a[:len(out)-i]
        d = len(a) / SR
        if cap: caps.append([round(t, 2), round(t + d + 0.1, 2), cap])
        t += d + 0.08
    print(f"{start:5.1f} -> {t:5.2f}")
for j in range(len(caps) - 1): caps[j][1] = min(caps[j][1], caps[j+1][0])
sf.write(f"vo_{voice}.wav", out, SR)
json.dump(caps, open("captions.json", "w"))
print(json.dumps(caps))

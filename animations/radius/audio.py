#!/usr/bin/env python3
"""Original soundtrack for the radius animation, timed to its events.

Soft synth pad + light pulse, a pop for each new patient, quiet ticks for ad
impressions, a whoosh on each camera move and a chime when the circle closes.
Everything is synthesized here, so there's nothing to license.

Usage: python3 audio.py events.json out.wav
"""
import json
import sys
import wave

import numpy as np

SR = 48000
DUR = 27.0
rng = np.random.default_rng(3)
n = int(SR * DUR)
t = np.arange(n) / SR
mix = np.zeros((n, 2))


def note(f):
    return 440.0 * 2 ** ((f - 69) / 12)


def add(sig, start, gain=1.0, pan=0.0):
    i = int(start * SR)
    if i >= n:
        return
    sig = sig[: n - i] * gain
    mix[i:i + len(sig), 0] += sig * (1 - pan) / 2 * 2 ** 0.5
    mix[i:i + len(sig), 1] += sig * (1 + pan) / 2 * 2 ** 0.5


def env(length, a, r):
    m = int(length * SR)
    e = np.ones(m)
    ai, ri = int(a * SR), int(r * SR)
    e[:ai] = np.linspace(0, 1, ai)
    e[-ri:] *= np.linspace(1, 0, ri)
    return e


def lowpass(x, cutoff):
    # Simple one-pole low-pass, enough to soften the pad.
    a = np.exp(-2 * np.pi * cutoff / SR)
    y = np.empty_like(x)
    acc = 0.0
    for i in range(len(x)):
        acc = (1 - a) * x[i] + a * acc
        y[i] = acc
    return y


# ---- Pad: slow, warm chords (A minor 9 -> F maj7 -> C add9 -> G6) ----
chords = [[57, 60, 64, 67, 71], [53, 57, 60, 64, 69], [48, 55, 60, 64, 62 + 12], [55, 59, 62, 64, 67]]
bar = DUR / 4
pad = np.zeros(n)
for k, ch in enumerate(chords):
    s, length = k * bar, bar + 1.0
    m = int(length * SR)
    tt = np.arange(m) / SR
    sig = np.zeros(m)
    for f in ch:
        for det in (-0.12, 0.12):  # light chorus
            sig += np.sin(2 * np.pi * note(f + det / 12) * tt) + 0.3 * np.sin(4 * np.pi * note(f) * tt)
    sig *= env(length, 1.2, 1.2) / len(ch)
    i = int(s * SR)
    pad[i:i + m] += sig[: n - i]
pad = lowpass(pad, 1400)
add(pad, 0, 0.32)

# ---- Pulse: soft low thump on each beat once the story starts ----
beat = 60 / 96
for b in np.arange(3.4, DUR - 1.0, beat):
    m = int(0.25 * SR)
    tt = np.arange(m) / SR
    f = 95 * np.exp(-tt * 18) + 42
    add(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt * 14), b, 0.28)

# ---- Events ----
ev = json.load(open(sys.argv[1]))
scale = [69, 72, 74, 76, 79, 81, 84, 86]  # A minor pentatonic, high
for k, pt in enumerate(sorted(ev["patients"])):
    f = note(scale[k % len(scale)] + (12 if k == 0 else 0))
    m = int(0.35 * SR)
    tt = np.arange(m) / SR
    pop = (np.sin(2 * np.pi * f * tt) + 0.4 * np.sin(2 * np.pi * 2 * f * tt)) * np.exp(-tt * (9 if k == 0 else 16))
    add(pop, pt, 0.5 if k == 0 else 0.16, pan=rng.uniform(-0.6, 0.6))
for at in ev["ads"][::3]:  # quiet ticks for ad impressions
    m = int(0.03 * SR)
    tick = rng.standard_normal(m) * np.exp(-np.arange(m) / SR * 200)
    add(tick, at, 0.035, pan=rng.uniform(-0.9, 0.9))


def whoosh(start, length, gain):
    m = int(length * SR)
    noise = rng.standard_normal(m)
    shape = np.sin(np.linspace(0, np.pi, m)) ** 2
    add(lowpass(noise, 900) * shape, start, gain)


whoosh(13.2, 2.2, 0.9)   # zoom out to the whole city
whoosh(17.0, 2.2, 0.7)   # zoom back in

# Chime as the 1-mile circle closes
for f, g in ((note(81), 0.32), (note(88), 0.2), (note(93), 0.12)):
    m = int(2.5 * SR)
    tt = np.arange(m) / SR
    add(np.sin(2 * np.pi * f * tt) * np.exp(-tt * 1.8), 19.35, g)

# Fade out and normalize with headroom
fade = int(1.2 * SR)
mix[-fade:] *= np.linspace(1, 0, fade)[:, None]
mix[: int(0.3 * SR)] *= np.linspace(0, 1, int(0.3 * SR))[:, None]
mix *= 0.7 / np.max(np.abs(mix))  # about -18 LUFS
with wave.open(sys.argv[2], "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((mix * 32767).astype(np.int16).tobytes())
print("wrote", sys.argv[2])

#!/usr/bin/env python3
"""Original soundtrack for an animated reel, timed to the scene's own events.

The scene sets window.EVENTS = {duration, pops, clicks, ticks, chimes,
whooshes: [[start, length], ...]}; dump it with
`node animations/record.js scene.html events.json 30 --events`.
Everything is synthesized here, so there's nothing to license.

Usage: python3 animations/soundtrack.py events.json out.wav
"""
import json
import sys
import wave

import numpy as np

SR = 48000
ev = json.load(open(sys.argv[1]))
DUR = float(ev["duration"])
n = int(SR * DUR)
rng = np.random.default_rng(5)
mix = np.zeros((n, 2))


def note(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def add(sig, start, gain=1.0, pan=0.0):
    i = int(start * SR)
    if i >= n or i < 0:
        return
    sig = sig[: n - i] * gain
    mix[i:i + len(sig), 0] += sig * (1 - pan) * 0.71
    mix[i:i + len(sig), 1] += sig * (1 + pan) * 0.71


def smooth(x, cutoff):
    # one-pole low-pass via an exponential kernel (vectorized enough for 1 min audio)
    a = np.exp(-2 * np.pi * cutoff / SR)
    k = (1 - a) * a ** np.arange(int(SR * 0.01))
    return np.convolve(x, k)[: len(x)]


# Bright, upbeat bed: plucked chord stabs on the beat + soft bass.
bpm = 112
beat = 60 / bpm
prog = [[60, 64, 67, 71], [57, 60, 64, 67], [53, 57, 60, 64], [55, 59, 62, 67]]  # Cmaj7 Am7 Fmaj7 G
b = 0
tpos = 0.0
while tpos < DUR - 0.5:
    chord = prog[(b // 8) % 4]
    m = int(0.5 * SR)
    tt = np.arange(m) / SR
    if b % 2 == 0:  # stab on every other beat
        sig = sum(np.sin(2 * np.pi * note(f) * tt) * np.exp(-tt * 7) for f in chord) / len(chord)
        add(sig, tpos, 0.22, pan=0.25 if b % 4 == 0 else -0.25)
    if b % 4 == 0:  # bass
        bass = np.sin(2 * np.pi * note(chord[0] - 24) * np.arange(int(beat * 2 * SR)) / SR)
        add(bass * np.exp(-np.arange(len(bass)) / SR * 2.2), tpos, 0.3)
    # soft kick + hat
    kt = np.arange(int(0.2 * SR)) / SR
    add(np.sin(2 * np.pi * np.cumsum(110 * np.exp(-kt * 20) + 45) / SR) * np.exp(-kt * 16), tpos, 0.35)
    h = rng.standard_normal(int(0.04 * SR)) * np.exp(-np.arange(int(0.04 * SR)) / SR * 120)
    add(h - smooth(h, 4000), tpos + beat / 2, 0.06)
    tpos += beat
    b += 1

scale = [72, 74, 76, 79, 81, 84]
for k, t in enumerate(sorted(ev.get("pops", []))):
    tt = np.arange(int(0.3 * SR)) / SR
    f = note(scale[k % len(scale)])
    add((np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt)) * np.exp(-tt * 18), t, 0.14,
        pan=rng.uniform(-0.6, 0.6))
for t in ev.get("clicks", []):  # UI tap
    tt = np.arange(int(0.06 * SR)) / SR
    add(np.sin(2 * np.pi * 1800 * tt) * np.exp(-tt * 90) + 0.5 * rng.standard_normal(len(tt)) * np.exp(-tt * 300), t, 0.25)
for t in ev.get("ticks", []):  # countdown tick
    tt = np.arange(int(0.03 * SR)) / SR
    add(np.sin(2 * np.pi * 2600 * tt) * np.exp(-tt * 160), t, 0.12)
for start, length in ev.get("whooshes", []):
    m = int(length * SR)
    noise = smooth(rng.standard_normal(m), 700)
    add(noise * np.sin(np.linspace(0, np.pi, m)) ** 2, start, 1.6)
for t in ev.get("chimes", []):
    tt = np.arange(int(2.0 * SR)) / SR
    for f, g in ((note(84), 0.3), (note(88), 0.2), (note(91), 0.14)):
        add(np.sin(2 * np.pi * f * tt) * np.exp(-tt * 2.2), t, g)

fade = int(1.0 * SR)
mix[-fade:] *= np.linspace(1, 0, fade)[:, None]
mix *= 0.7 / np.max(np.abs(mix))
with wave.open(sys.argv[2], "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((mix * 32767).astype(np.int16).tobytes())
print("wrote", sys.argv[2])

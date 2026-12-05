"""
HOLLOW - audio engine.

Everything you hear is synthesised at start-up with numpy DSP:
  * FFT filters (low/high/band-pass, vowel formants)
  * convolution reverb with generated stereo impulse responses
  * additive oscillators, pitch-jittered voices, waveshaping distortion
  * seamless music loops (frequencies quantised to the loop length and
    reverb folded circularly so the loop point is inaudible)

At run time the AudioEngine provides 3D positional sound (equal-power
stereo panning, distance roll-off, muffled variants when a wall is in
the way) and a layered dynamic score that reacts to the monsters.
"""

import math
import random

import numpy as np
import pygame

from config import SR, RESERVED

RNG = np.random.default_rng(1313)
TAU = 2 * np.pi


# ==================================================================
# DSP helpers
# ==================================================================

def secs(d):
    return np.arange(int(SR * d)) / SR


def noise(n):
    return RNG.standard_normal(n)


def _pow2(n):
    """Smallest 2^a * 3^b * 5^c >= n (fast FFT sizes)."""
    best = 1 << max(1, int(n - 1).bit_length())
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            p = p35
            while p < n:
                p *= 2
            if p < best:
                best = p
            p35 *= 3
        p5 *= 5
    return best


def spectral(x, response, circular=False):
    n = len(x)
    size = n if circular else _pow2(n + 4096)
    spec = np.fft.rfft(x, size)
    freqs = np.fft.rfftfreq(size, 1.0 / SR)
    return np.fft.irfft(spec * response(freqs), size)[:n]


def lp(x, fc, order=2, circular=False):
    return spectral(x, lambda f: 1.0 / np.sqrt(1.0 + (f / fc) ** (2 * order)),
                    circular)


def hp(x, fc, order=2, circular=False):
    return spectral(x, lambda f: 1.0 / np.sqrt(
        1.0 + (fc / np.maximum(f, 1e-3)) ** (2 * order)), circular)


def bp(x, lo, hi, order=2, circular=False):
    def resp(f):
        a = 1.0 / np.sqrt(1.0 + (f / hi) ** (2 * order))
        b = 1.0 / np.sqrt(1.0 + (lo / np.maximum(f, 1e-3)) ** (2 * order))
        return a * b
    return spectral(x, resp, circular)


VOWELS = {
    "aa": [(730, 1.0), (1090, 0.6), (2440, 0.25)],
    "oo": [(320, 1.0), (870, 0.45), (2250, 0.15)],
    "eh": [(530, 1.0), (1840, 0.5), (2480, 0.2)],
    "ee": [(280, 1.0), (2250, 0.45), (2900, 0.25)],
}


def formant(x, vowel, width=110, circular=False):
    peaks = VOWELS[vowel] if isinstance(vowel, str) else vowel

    def resp(f):
        r = np.zeros_like(f)
        for c, g in peaks:
            r += g * np.exp(-((f - c) / width) ** 2)
        return r
    return spectral(x, resp, circular)


def convolve(x, ir, circular=False):
    n = len(x)
    if circular:
        ir = ir[:n]
        return np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(ir, n), n)
    size = _pow2(n + len(ir))
    y = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(ir, size), size)
    return y[:n + len(ir) - 1]


_IR_CACHE = {}


def impulse(seconds, decay, damp, predelay=0.012):
    key = (round(seconds, 2), round(decay, 2), int(damp), round(predelay, 4))
    ir = _IR_CACHE.get(key)
    if ir is None:
        ir = _make_impulse(seconds, decay, damp, predelay)
        _IR_CACHE[key] = ir
    return ir


def _make_impulse(seconds, decay, damp, predelay):
    n = int(SR * seconds)
    t = np.arange(n) / SR
    ir = noise(n) * np.exp(-t / decay)
    ir = lp(ir, damp)
    ir = np.concatenate([np.zeros(int(SR * predelay)), ir])
    return ir / np.sqrt(np.sum(ir ** 2) + 1e-12)


def reverb(x, seconds=2.0, decay=0.6, wet=0.3, damp=4500, predelay=0.015,
           circular=False):
    """Stereo convolution reverb. Accepts mono or stereo, returns stereo."""
    if x.ndim == 1:
        xl = xr = x
    else:
        xl, xr = x[:, 0], x[:, 1]
    if circular:
        seconds = min(seconds, len(xl) / SR * 0.95)
    irl = impulse(seconds, decay, damp, predelay)
    irr = impulse(seconds, decay, damp, predelay * 1.37)
    yl = convolve(xl, irl, circular)
    yr = convolve(xr, irr, circular)
    n = max(len(yl), len(yr))
    if len(yl) < n:
        yl = np.concatenate([yl, np.zeros(n - len(yl))])
    if len(yr) < n:
        yr = np.concatenate([yr, np.zeros(n - len(yr))])
    dl = np.zeros(n)
    dr = np.zeros(n)
    dl[:len(xl)] = xl
    dr[:len(xr)] = xr
    peak = max(np.max(np.abs(xl)), 1e-9)
    wet_peak = max(np.max(np.abs(yl)), 1e-9)
    k = wet * peak / wet_peak * 1.6
    return np.stack([dl + yl * k, dr + yr * k], axis=1)


def fade_tail(x, seconds=0.02):
    n = min(len(x), int(SR * seconds))
    if n > 0:
        ramp = np.linspace(1, 0, n)
        if x.ndim == 1:
            x[-n:] *= ramp
        else:
            x[-n:] *= ramp[:, None]
    return x


def drive(x, amount):
    return np.tanh(x * amount) / np.tanh(amount)


def norm(x, peak=1.0):
    m = np.max(np.abs(x))
    return x * (peak / m) if m > 0 else x


_TABLES = {}
TABLE_N = 8192


def _table(harmonics, tilt):
    """One period of a band-limited saw (additive), cached."""
    key = (harmonics, round(tilt, 3))
    table = _TABLES.get(key)
    if table is None:
        ph = np.arange(TABLE_N) / TABLE_N * TAU
        table = np.zeros(TABLE_N)
        for k in range(1, harmonics + 1):
            table += np.sin(ph * k) / (k ** tilt)
        _TABLES[key] = table
    return table


def saw(freq, t, harmonics=14, phase=0.0):
    """Band-limited saw via wavetable lookup (fast for long loops)."""
    harmonics = max(1, min(harmonics, int(15000 / max(freq, 1.0))))
    table = _table(harmonics, 1.0)
    pos = (freq * t + phase / TAU) % 1.0
    return table[(pos * TABLE_N).astype(np.int64) & (TABLE_N - 1)]


def saw_phase(phase, harmonics=14, tilt=1.0):
    table = _table(harmonics, tilt)
    pos = (phase / TAU) % 1.0
    return table[(pos * TABLE_N).astype(np.int64) & (TABLE_N - 1)]


def smooth_random(n, rate):
    """Smooth random signal (roughly -1..1) changing at about `rate` Hz."""
    r = lp(noise(n), rate, order=1)
    return r / (np.std(r) * 2.5 + 1e-9)


def place(buf, sig, start):
    """Add sig into buf at sample index start, wrapping around (loops)."""
    n = len(buf)
    i = int(start) % n
    while len(sig):
        k = min(n - i, len(sig))
        buf[i:i + k] += sig[:k]
        sig = sig[k:]
        i = 0


def mix_at(buf, sig, start):
    """Add sig into buf at index start (no wrapping, clipped to buf)."""
    start = int(start)
    k = min(len(sig), len(buf) - start)
    if k > 0:
        buf[start:start + k] += sig[:k]


def pan_stereo(x, pan):
    a = (pan + 1) * math.pi / 4
    return np.stack([x * math.cos(a), x * math.sin(a)], axis=1)


def bell(f, dur, t=None, detune=0.0):
    t = secs(dur) if t is None else t
    f = f * (1 + detune)
    parts = [(1.0, 1.0, 1.6), (2.0, 0.45, 0.9), (2.76, 0.35, 0.6),
             (5.4, 0.18, 0.3), (8.93, 0.08, 0.18)]
    y = np.zeros_like(t)
    for ratio, amp, dec in parts:
        y += amp * np.sin(TAU * f * ratio * t) * np.exp(-t / dec)
    y[:int(SR * 0.002)] *= np.linspace(0, 1, int(SR * 0.002))
    return y


def modal(freqs, decays, dur, amps=None):
    t = secs(dur)
    y = np.zeros_like(t)
    for i, (f, d) in enumerate(zip(freqs, decays)):
        a = amps[i] if amps else 1.0 / (i + 1)
        y += a * np.sin(TAU * f * t + RNG.uniform(0, TAU)) * np.exp(-t / d)
    return y


# ==================================================================
# sound designs (all return float arrays, mono or stereo)
# ==================================================================

def s_footstep(run):
    d = 0.3
    t = secs(d)
    n = len(t)
    nz = noise(n)
    click = hp(nz * np.exp(-t / 0.004), 2500) * (0.9 if run else 0.55)
    grit = bp(nz * np.exp(-t / (0.03 if run else 0.045)), 350, 3500) * 0.8
    thump = np.sin(TAU * RNG.uniform(58, 75) * t) * np.exp(-t / 0.03) * \
        (1.4 if run else 0.8)
    scuff = np.zeros(n)
    off = int(SR * RNG.uniform(0.03, 0.06))
    scuff[off:] = grit[:n - off] * 0.5
    x = lp(click + grit + thump + scuff, 5200 if run else 3600)
    return reverb(fade_tail(x), 1.0, 0.28, 0.2, 3800)


def s_monster_step():
    d = 1.1
    t = secs(d)
    n = len(t)
    thud = np.sin(TAU * RNG.uniform(38, 48) * t) * np.exp(-t / 0.1) + \
        0.5 * np.sin(TAU * 88 * t) * np.exp(-t / 0.05)
    body = lp(noise(n) * np.exp(-t / 0.08), 320) * 1.4
    start = RNG.uniform(0.1, 0.16)
    env = np.clip((t - start) / 0.08, 0, 1) * np.exp(-np.maximum(t - start, 0)
                                                     / 0.22)
    scrape = bp(noise(n), 600, 2600) * env * 0.45 * \
        (1 + 0.6 * np.sin(TAU * 23 * t))
    x = drive(thud + body + scrape, 1.6)
    return reverb(fade_tail(x), 2.8, 0.9, 0.45, 2600)


def s_growl(f0, vowel, d=2.3):
    t = secs(d)
    n = len(t)
    shape = np.sin(np.pi * np.clip(t / d, 0, 1)) ** 0.6
    f = f0 * (1 + 0.08 * smooth_random(n, 5) + 0.15 * shape)
    phase = TAU * np.cumsum(f) / SR
    src = saw_phase(phase, 24, 0.8)
    rough = 1 + 0.8 * smooth_random(n, 45)
    src *= rough
    breath = bp(noise(n), 300, 3200) * 0.5
    v = formant(src + breath, vowel, 130) + lp(src, 220) * 0.5
    env = (1 - np.exp(-t / 0.25)) * np.exp(-np.maximum(t - d * 0.65, 0) / 0.3)
    v = drive(v * env, 2.6)
    return reverb(fade_tail(v), 3.0, 1.0, 0.45, 3000)


def s_scream(d=1.6, base=420, peak=1000, drive_amt=4.0):
    t = secs(d)
    n = len(t)
    f = base + (peak - base) * (1 - np.exp(-t / 0.12)) - \
        (peak - base) * 0.45 * np.clip((t - 0.6) / 1.0, 0, 1)
    f *= 1 + 0.035 * np.sin(TAU * 7.5 * t) + 0.02 * smooth_random(n, 12)
    src = np.zeros(n)
    for det in (1.0, 1.013, 0.987, 1.414):
        src += saw_phase(TAU * np.cumsum(f * det) / SR, 10)
    src = formant(src, "aa", 220) + src * 0.25
    rasp = hp(noise(n), 1500) * 0.8
    env = np.clip(t / 0.03, 0, 1) * np.exp(-np.maximum(t - d * 0.6, 0) / 0.25)
    x = hp(drive((src + rasp) * env, drive_amt), 250)
    return reverb(fade_tail(x), 3.5, 1.2, 0.45, 5000)


def s_jumpscare():
    d = 2.4
    t = secs(d)
    n = len(t)
    scream = s_scream(d, 500, 1450, 6.0)[:n]
    boom_f = 55 * np.exp(-t / 0.8) + 24
    boom = np.sin(TAU * np.cumsum(boom_f) / SR) * np.exp(-t / 0.7) * 2.2
    boom += lp(noise(n), 200) * np.exp(-t / 0.4) * 1.5
    shriek = np.zeros(n)
    for f in (1180, 1243, 1310, 2150, 2290):
        shriek += np.sin(TAU * f * t) * (0.6 + 0.4 * np.sin(TAU * 31 * t))
    shriek *= np.exp(-t / 1.0) * 0.25
    burst = noise(n) * np.exp(-t / 0.08) * 1.2
    mono = drive(boom + shriek + burst, 3.0)
    out = scream * 1.0 + np.stack([mono, mono], 1)
    return norm(fade_tail(out, 0.3), 1.0)


def s_heartbeat():
    d = 0.55
    t = secs(d)
    y = np.zeros(len(t))
    for t0, amp in ((0.0, 1.0), (0.21, 0.7)):
        tt = t - t0
        m = tt >= 0
        f = 58 - 22 * np.clip(tt[m] / 0.15, 0, 1)
        y[m] += amp * np.sin(TAU * np.cumsum(f) / SR) * np.exp(-tt[m] / 0.05)
    return drive(lp(y, 160), 1.5)


def s_breath_loop(length, intensity):
    t = secs(length)
    n = len(t)
    cyc = length / 2.0

    def win(t0, t1):
        x = np.clip((t % cyc - t0) / (t1 - t0), 0, 1)
        return np.sin(np.pi * x) ** 1.5

    inhale = bp(noise(n), 900, 3400, circular=True) * \
        win(0.0, cyc * 0.42) * 0.8
    exhale = bp(noise(n), 300, 1700, circular=True) * \
        win(cyc * 0.5, cyc * 0.95) * 1.1
    voiced = formant(saw(round(140 * length) / length, t, 20), "aa", 120,
                     circular=True) * win(cyc * 0.5, cyc * 0.95) * 0.12
    x = (inhale + exhale + voiced * intensity)
    st = np.stack([x, np.roll(x, 120)], 1)
    return st


def s_monster_breath():
    L = 4.0
    t = secs(L)
    n = len(t)
    am = 0.5 + 0.5 * np.sin(TAU * 0.5 * t) ** 3
    air = bp(noise(n), 150, 800, circular=True) * am
    f = round(46 * L) / L
    rough = 1 + 0.9 * lp(noise(n), 35, 1, circular=True) / 0.05
    rough = np.clip(rough, 0, 3)
    voice = lp(saw(f, t, 16) * rough, 500, circular=True) * am * 0.4
    x = drive(air + voice, 2.0)
    return reverb(x, 1.5, 0.5, 0.3, 2500, circular=True)


def s_grind_loop():
    L = 2.5
    t = secs(L)
    n = len(t)
    x = lp(noise(n), 380, circular=True) * (1 + 0.5 * np.sin(TAU * 1.6 * t))
    x += bp(noise(n), 1500, 4500, circular=True) * 0.25 * \
        (lp(noise(n), 20, 1, circular=True) > 0.0)
    x += np.sin(TAU * round(36 * L) / L * t) * 0.6
    return reverb(drive(x, 1.5), 1.5, 0.6, 0.3, 2500, circular=True)


def s_hiss_loop():
    L = 2.0
    t = secs(L)
    n = len(t)
    x = hp(noise(n), 2200, circular=True) * 0.6
    crackle = np.zeros(n)
    for _ in range(90):
        crackle[RNG.integers(0, n)] = RNG.uniform(-3, 3)
    x += bp(crackle, 1500, 7000, circular=True)
    return np.stack([x, np.roll(x, 300)], 1)


def s_buzz():
    d = 0.4
    t = secs(d)
    y = np.zeros(len(t))
    for k in range(1, 30, 2):
        y += np.sin(TAU * 100 * k * t) / k
    gate = (smooth_random(len(t), 25) > -0.2).astype(float)
    return lp(y * gate * np.exp(-t / 0.3), 4000)


def s_click():
    d = 0.09
    t = secs(d)
    y = np.zeros(len(t))
    for t0 in (0.0, 0.045):
        tt = t - t0
        m = tt >= 0
        y[m] += noise(m.sum()) * np.exp(-tt[m] / 0.003)
    return reverb(hp(y, 1800), 0.4, 0.1, 0.15)


def s_battery_dead():
    d = 0.8
    t = secs(d)
    f = 900 * np.exp(-t / 0.25) + 120
    y = np.sin(TAU * np.cumsum(f) / SR) * np.exp(-t / 0.4) * 0.6
    return reverb(y, 1.0, 0.3, 0.2)


def s_fuse():
    d = 3.0
    t = secs(d)
    y = np.zeros(len(t))
    for i, f in enumerate((1318.5, 987.8, 784.0, 1046.5)):
        note = bell(f, d - i * 0.13, detune=RNG.uniform(-0.006, 0.006))
        mix_at(y, note * (1 - i * 0.15), SR * i * 0.13)
    hum = np.sin(TAU * 98 * t) * np.sin(np.pi * np.clip(t / d, 0, 1)) * 0.2
    return reverb(y + hum, 3.5, 1.2, 0.55, 6000)


def s_battery():
    d = 0.35
    t = secs(d)
    f = 800 + 900 * t / d
    whine = np.sin(TAU * np.cumsum(f) / SR) * np.exp(-t / 0.2) * 0.25
    clk = hp(noise(len(t)) * np.exp(-t / 0.004), 2000)
    return reverb(whine + clk, 0.6, 0.15, 0.15)


def s_paper():
    d = 0.6
    t = secs(d)
    env = np.zeros(len(t))
    for _ in range(6):
        c = RNG.uniform(0.02, 0.5)
        env += np.exp(-((t - c) / 0.03) ** 2) * RNG.uniform(0.4, 1.0)
    return reverb(bp(noise(len(t)), 1500, 7500) * env, 0.6, 0.15, 0.2)


def s_pills():
    d = 0.5
    t = secs(d)
    y = np.zeros(len(t))
    for _ in range(9):
        i = RNG.integers(0, len(t) - 400)
        y[i:i + 200] += noise(200) * np.exp(-np.arange(200) / 30)
    return reverb(bp(y, 2500, 9000), 0.5, 0.15, 0.2)


def s_locker():
    d = 1.3
    t = secs(d)
    n = len(t)
    cf = 200 + 120 * smooth_random(n, 3)
    creak = np.sin(TAU * np.cumsum(cf) / SR)
    friction = (np.sin(TAU * 32 * t) > 0.6).astype(float)
    creak = bp(creak * friction + noise(n) * 0.1 * friction, 150, 2500)
    creak *= np.clip(t / 0.05, 0, 1) * np.exp(-np.maximum(t - 0.4, 0) / 0.05)
    hit = np.zeros(n)
    clang = modal([233, 617, 1047, 1567, 2389], [0.5, 0.35, 0.25, 0.18, 0.1],
                  d - 0.42)
    mix_at(hit, clang * 0.8, SR * 0.42)
    thump = np.zeros(n)
    tt = t - 0.42
    m = tt >= 0
    thump[m] = np.sin(TAU * 80 * tt[m]) * np.exp(-tt[m] / 0.05)
    return reverb(creak * 0.7 + hit + thump, 1.6, 0.5, 0.3, 3500)


def s_gasp():
    d = 0.7
    t = secs(d)
    n = len(t)
    env = np.clip(t / 0.06, 0, 1) * np.exp(-np.maximum(t - 0.12, 0) / 0.15)
    air = bp(noise(n), 700, 3600) * env
    voiced = formant(saw(230, t, 20), "aa", 140) * env * 0.35
    return reverb(air + voiced, 0.8, 0.25, 0.2)


def s_flare_ignite():
    d = 0.9
    t = secs(d)
    n = len(t)
    burst = hp(noise(n), 900) * np.clip(t / 0.01, 0, 1) * np.exp(-t / 0.35)
    pop = np.sin(TAU * 140 * t) * np.exp(-t / 0.03)
    return reverb(burst + pop, 1.0, 0.3, 0.2)


def s_ding():
    d = 2.5
    y = bell(880, d) * 0.7
    y2 = bell(698.5, d - 0.35)
    out = np.zeros(len(y))
    out += y
    off = int(SR * 0.35)
    k = min(len(y2), len(out) - off)
    out[off:off + k] += y2[:k]
    return reverb(out, 2.5, 0.8, 0.4)


def s_hum_loop():
    L = 3.0
    t = secs(L)
    n = len(t)
    x = np.zeros(n)
    for k, a in ((1, 1.0), (2, 0.5), (3, 0.25), (5, 0.1)):
        x += a * np.sin(TAU * round(55 * k * L) / L * t)
    x *= 1 + 0.2 * np.sin(TAU * round(0.66 * L) / L * t)
    x += lp(noise(n), 200, circular=True) * 1.5
    rattle = bp(noise(n), 2000, 5000, circular=True) * 0.08
    return reverb(x + rattle, 1.0, 0.4, 0.25, circular=True)


def s_doors():
    d = 1.6
    t = secs(d)
    n = len(t)
    rumble = lp(noise(n), 160) * np.sin(np.pi * np.clip(t / 1.2, 0, 1)) * 2
    squeal = np.sin(TAU * (2100 + 200 * np.sin(TAU * 3 * t)) * t) * \
        np.sin(np.pi * np.clip(t / 1.2, 0, 1)) * 0.06
    end = np.zeros(n)
    clang = modal([180, 410, 760, 1210], [0.4, 0.3, 0.2, 0.1], d - 1.2)
    mix_at(end, clang, SR * 1.2)
    return reverb(rumble + squeal + end, 2.0, 0.7, 0.35)


def s_bang_far():
    d = 1.5
    t = secs(d)
    x = modal([92, 141, 223, 317, 452], [1.2, 0.9, 0.6, 0.4, 0.3], d)
    x += lp(noise(len(t)) * np.exp(-t / 0.05), 800) * 2
    return reverb(lp(x, 1300), 4.5, 1.6, 0.75, 2500)


def s_creak():
    d = 1.9
    t = secs(d)
    n = len(t)
    f = 140 + 70 * smooth_random(n, 2)
    tone = np.sin(TAU * np.cumsum(f) / SR)
    fr = 22 + 10 * smooth_random(n, 1)
    friction = (np.sin(TAU * np.cumsum(fr) / SR) > 0.5).astype(float)
    x = bp(tone * friction, 100, 2000) * np.sin(np.pi * t / d)
    return reverb(x, 3.0, 1.0, 0.5, 3000)


def s_drip():
    d = 0.08
    t = secs(d)
    f = 1500 - 700 * t / d
    y = np.sin(TAU * np.cumsum(f) / SR) * np.exp(-t / 0.015)
    out = np.zeros(int(SR * 0.08))
    out[:len(y)] = y
    return reverb(out, 2.5, 0.9, 0.65, 6000)


def s_whisper():
    d = 2.0
    n = int(SR * d)
    out = np.zeros(n)
    block = int(SR * 0.06)
    hop = block // 2
    win = np.hanning(block)
    talking = True
    for start in range(0, n - block, hop):
        if RNG.random() < 0.12:
            talking = not talking
        if not talking:
            continue
        seg = noise(block) * win
        f1 = RNG.uniform(300, 900)
        f2 = RNG.uniform(1100, 2600)
        seg = formant(seg, [(f1, 1.0), (f2, 0.7), (3200, 0.3)], 160)
        out[start:start + block] += seg * RNG.uniform(0.5, 1.0)
    out = hp(out, 450) * np.sin(np.pi * np.arange(n) / n) ** 0.5
    return reverb(out, 1.4, 0.45, 0.35, 6000)


def s_door_slam():
    d = 1.2
    t = secs(d)
    n = len(t)
    thump = np.sin(TAU * 70 * t) * np.exp(-t / 0.08) * 1.5
    rattle = modal([310, 520, 870, 1330], [0.3, 0.2, 0.15, 0.1], d) * 0.6
    burst = lp(noise(n) * np.exp(-t / 0.03), 2000)
    return reverb(thump + rattle + burst, 3.5, 1.2, 0.6, 3000)


def s_radio():
    d = 1.8
    t = secs(d)
    n = len(t)
    gate = (smooth_random(n, 18) > 0.1).astype(float)
    st = bp(noise(n), 300, 3400) * gate * 0.6
    voice = formant(saw(180 + 40 * np.sin(TAU * 2 * t[0]), t, 25), "eh",
                    150) * (smooth_random(n, 6) > 0.3) * 0.5
    beep = np.sin(TAU * 1000 * t) * (np.sin(TAU * 3 * t) > 0.6) * 0.12
    x = drive(st + voice + beep, 2.5)
    return reverb(lp(x, 3500), 2.0, 0.7, 0.4)


LULLABY = [(69, 0.6), (74, 0.6), (77, 0.6), (76, 0.6), (74, 0.9), (69, 0.3),
           (70, 0.6), (69, 0.6), (67, 0.6), (69, 1.2), (74, 0.6), (77, 0.6),
           (81, 0.6), (79, 0.6), (77, 0.6), (76, 1.2), (74, 0.6), (73, 0.6),
           (74, 1.8)]


def midi(n):
    return 440.0 * 2 ** ((n - 69) / 12)


def music_box(notes, length, start=0.0, wobble=0.012, transpose=0):
    buf = np.zeros(int(SR * length))
    pos = start
    for note, dur in notes:
        f = midi(note + transpose)
        tone = bell(f, 2.4, detune=RNG.uniform(-wobble, wobble)) * 0.6
        tick = hp(noise(400) * np.exp(-np.arange(400) / 40), 3000) * 0.08
        place(buf, tone, pos * SR)
        place(buf, tick, pos * SR)
        pos += dur * RNG.uniform(0.96, 1.06)
    return buf


def s_musicbox_far():
    seg = LULLABY[RNG.integers(0, 8):][:5]
    total = sum(d for _, d in seg) + 2.5
    buf = music_box(seg, total, 0.05, 0.02)
    return reverb(lp(buf, 2400), 4.0, 1.5, 0.7, 3000)


def s_howl():
    d = 3.8
    t = secs(d)
    n = len(t)
    f = 160 + 170 * np.sin(np.pi * np.clip(t / (d * 0.55), 0, 1)) - \
        40 * np.clip((t - d * 0.55) / (d * 0.45), 0, 1)
    f *= 1 + 0.025 * np.sin(TAU * 5.5 * t)
    src = saw_phase(TAU * np.cumsum(f) / SR, 18)
    v = formant(src, "oo", 150) * (1 - t / d * 0.4) + \
        formant(src, "aa", 150) * (t / d * 0.6)
    env = np.clip(t / 0.4, 0, 1) * np.exp(-np.maximum(t - d * 0.7, 0) / 0.4)
    x = lp(drive(v * env, 2.0), 1800)
    return reverb(x, 5.0, 1.8, 0.7, 2200)


def s_skitter():
    d = 0.6
    n = int(SR * d)
    y = np.zeros(n)
    for _ in range(RNG.integers(7, 12)):
        i = RNG.integers(0, n - 200)
        y[i:i + 90] += noise(90) * np.exp(-np.arange(90) / 12)
    return reverb(bp(y, 1800, 7000), 1.2, 0.4, 0.3)


def s_chitter():
    d = 0.7
    t = secs(d)
    f = 1100 + 300 * np.sin(TAU * 9 * t)
    src = saw_phase(TAU * np.cumsum(f) / SR, 8)
    am = (np.sin(TAU * 38 * t) > 0).astype(float)
    x = drive(src * am * np.exp(-t / 0.4), 2.0)
    return reverb(hp(x, 600), 1.5, 0.5, 0.35)


def s_banish():
    d = 2.2
    t = secs(d)
    y = np.zeros(len(t))
    for f in (523.3, 659.3, 784.0, 1046.5):
        y += bell(f, d) * 0.5
    sweep = np.sin(TAU * np.cumsum(200 + 1600 * t / d) / SR) * \
        np.exp(-t / 0.6) * 0.3
    return reverb(y + sweep, 3.0, 1.2, 0.6, 7000)


def s_static_burst():
    d = 0.35
    t = secs(d)
    return hp(noise(len(t)) * np.exp(-t / 0.12), 1000) * 0.7


# ==================================================================
# music loops
# ==================================================================

def q(f, length):
    return max(1, round(f * length)) / length


def m_drone():
    L = 28.0
    t = secs(L)
    n = len(t)
    x = 0.55 * np.sin(TAU * q(36.71, L) * t)
    x += 0.4 * np.sin(TAU * q(36.95, L) * t)
    x += 0.32 * np.sin(TAU * q(55.0, L) * t) * \
        (0.6 + 0.4 * np.sin(TAU * q(0.05, L) * t))
    voices = [(73.42, 0.031, 0.0), (77.78, 0.047, 1.3), (110.0, 0.0625, 2.1),
              (155.56, 0.094, 0.7), (207.65, 0.0781, 4.0)]
    for f, lfo, ph in voices:
        v = saw(q(f, L), t, 12) + saw(q(f * 1.006, L), t, 12)
        amp = (0.5 + 0.5 * np.sin(TAU * q(lfo, L) * t + ph)) ** 2
        x += v * amp * 0.11
    x = lp(x, 850, circular=True)
    air = lp(hp(noise(n), 200, circular=True), 1400, circular=True)
    x += air * 0.035 * (0.6 + 0.4 * np.sin(TAU * q(0.0625, L) * t))
    ts = secs(9.0)
    swell = np.exp(-((ts - 4.5) / 2.2) ** 2)
    for _ in range(3):
        seg = np.zeros(len(ts))
        for f in (1130.0, 1597.0, 2210.0):
            seg += np.sin(TAU * f * RNG.uniform(0.98, 1.02) * ts)
        place(x, seg * swell * 0.025, RNG.uniform(0, L) * SR)
    return reverb(x, 5.0, 1.8, 0.45, 2800, circular=True)


def m_tension():
    L = 16.0
    t = secs(L)
    n = len(t)
    x = np.zeros(n)
    for f in (440.0, 466.16, 622.25, 659.26, 311.13):
        trem = 0.55 + 0.45 * np.sin(TAU * q(6.5, L) * t + RNG.uniform(0, 6))
        x += saw(q(f, L), t, 10) * trem * 0.07
    x = lp(x, 3200, circular=True) * (0.6 + 0.4 * np.sin(TAU * q(1 / 16, L) * t))
    fc = q(2000, L)
    glide = np.sin(TAU * np.cumsum(fc + 350 * np.sin(TAU * t / L)) / SR)
    x += glide * 0.025
    tp = secs(0.5)
    pulse = np.sin(TAU * 48 * tp) * np.exp(-tp / 0.08) * 0.5
    for i in range(16):
        place(x, pulse, i * SR)
    return reverb(x, 3.0, 1.0, 0.4, 4000, circular=True)


def m_chase():
    bpm = 132
    beat = 60 / bpm
    L = 16 * beat
    n = int(SR * L)
    x = np.zeros(n)
    step = beat / 4

    def tom(f0, dur=0.5):
        t = secs(dur)
        f = f0 * (1 + 0.9 * np.exp(-t / 0.03))
        y = np.sin(TAU * np.cumsum(f) / SR) * np.exp(-t / 0.22)
        y += lp(noise(len(t)) * np.exp(-t / 0.03), 1500) * 0.4
        return y

    pattern = [(0, 70), (3, 70), (6, 92), (8, 60), (10, 92), (11, 80),
               (14, 110)]
    for bar in range(4):
        for s, f in pattern:
            place(x, tom(f) * (1.2 if s == 0 else 0.9),
                  (bar * 16 + s) * step * SR)
        for s in (4, 12):
            place(x, modal([400, 1017, 1600, 2450], [0.3, 0.2, 0.12, 0.08],
                           0.6) * 0.5, (bar * 16 + s) * step * SR)
    t8 = secs(beat / 2)
    for i in range(32):
        bass = np.sin(TAU * 41.2 * t8) * np.exp(-t8 / 0.15)
        place(x, drive(bass, 2.0) * 0.8, i * beat / 2 * SR)
    for bar in (0, 2):
        ts = secs(beat * 2)
        stab = saw(73.42, ts, 16) + saw(103.83, ts, 16) + saw(146.83, ts, 12)
        stab = lp(stab * np.exp(-ts / 0.5), 1300) * 0.35
        place(x, stab, bar * 16 * step * SR)
    tr = secs(beat * 4)
    riser = bp(noise(len(tr)), 800, 5000) * (tr / tr[-1]) ** 2 * 0.4
    place(x, riser, 12 * beat * SR)
    x = drive(x, 1.6)
    return reverb(x, 1.2, 0.4, 0.22, 5000, circular=True)


def m_menu():
    L = 26.0
    t = secs(L)
    n = len(t)
    x = 0.45 * np.sin(TAU * q(36.71, L) * t) + \
        0.3 * np.sin(TAU * q(55.0, L) * t)
    for f, lfo in ((73.42, 0.077), (87.31, 0.038), (110.0, 0.115)):
        x += saw(q(f, L), t, 10) * (0.5 + 0.5 * np.sin(TAU * q(lfo, L) * t)) \
            * 0.08
    x = lp(x, 700, circular=True)
    box = music_box(LULLABY, L, 1.0, 0.014)
    box = lp(box, 4500, circular=True) * 0.9
    crackle = np.zeros(n)
    idx = RNG.integers(0, n, 600)
    crackle[idx] = RNG.uniform(-1, 1, 600)
    crackle = bp(crackle, 800, 6000, circular=True) * 0.6
    mix = x + box + crackle
    return reverb(mix, 4.0, 1.5, 0.45, 3500, circular=True)


def m_gameover():
    L = 12.0
    t = secs(L)
    x = np.zeros(len(t))
    for f in (32.7, 34.65, 49.0, 69.3, 73.42):
        x += saw(q(f, L), t, 10) * 0.12
    x = lp(x, 500, circular=True)
    x *= 0.7 + 0.3 * np.sin(TAU * q(0.25, L) * t) ** 2
    for i in range(3):
        c = i * 4.0
        tt = (t - c) % L
        swell = (tt / 4.0) ** 3 * (tt < 4.0)
        x += bp(noise(len(t)), 400, 3000, circular=True) * swell * 0.15
    return reverb(x, 5.0, 2.0, 0.55, 2000, circular=True)


# ==================================================================
# engine
# ==================================================================

class Loop:

    def __init__(self, channel, sound, rate=1.5):
        self.channel = channel
        self.sound = sound
        self.volume = 0.0
        self.target = 0.0
        self.pan = 0.0
        self.rate = rate
        self.playing = False


class AudioEngine:

    LOOP_NAMES = ["drone", "tension", "chase", "menu", "gameover", "breath",
                  "m_breath", "grind", "hiss", "hum"]

    def __init__(self):
        self.enabled = False
        self.sounds = {}
        self.loops = {}
        self.channels = 2
        self._done = 0
        self._total = 1
        self._rest = []
        try:
            init = pygame.mixer.get_init()
            if not init:
                pygame.mixer.init(SR, -16, 2, 1024)
                init = pygame.mixer.get_init()
            if init:
                self.channels = init[2]
                pygame.mixer.set_num_channels(40)
                pygame.mixer.set_reserved(RESERVED)
                self.enabled = True
        except pygame.error:
            self.enabled = False

    # ------------------------------------------------------------

    def make(self, data, gain=1.0):
        x = np.asarray(data, dtype=np.float64)
        if x.ndim == 1:
            x = np.stack([x, x], 1)
        peak = np.max(np.abs(x))
        if peak > 0:
            x = x / peak * gain
        pcm = (np.clip(x, -1, 1) * 32000).astype(np.int16)
        if self.channels == 1:
            pcm = pcm.mean(axis=1).astype(np.int16)
        elif self.channels > 2:
            pcm = np.tile(pcm[:, :1], (1, self.channels))
        return pygame.sndarray.make_sound(np.ascontiguousarray(pcm))

    def build(self, progress):
        if not self.enabled:
            progress(1.0)
            return

        def muffle(x):
            if x.ndim == 1:
                return lp(x, 550)
            return np.stack([lp(x[:, 0], 550), lp(x[:, 1], 550)], 1)

        jobs = []

        def add(name, fn, gain, variants=1, muffled=False):
            jobs.append((name, fn, gain, variants, muffled))

        add("step", lambda: s_footstep(False), 0.28, 5)
        add("step_run", lambda: s_footstep(True), 0.5, 5)
        add("m_step", s_monster_step, 0.95, 4, True)
        add("growl", lambda: s_growl(RNG.choice([52, 64, 78]),
                                     RNG.choice(["aa", "oo", "eh"])),
            0.95, 4, True)
        add("scream", s_scream, 1.0, 2)
        add("jumpscare", s_jumpscare, 1.0)
        add("heart", s_heartbeat, 0.9)
        add("click", s_click, 0.45)
        add("buzz", s_buzz, 0.25)
        add("dead_battery", s_battery_dead, 0.4)
        add("fuse", s_fuse, 0.6)
        add("battery", s_battery, 0.45)
        add("paper", s_paper, 0.5)
        add("pills", s_pills, 0.5)
        add("locker", s_locker, 0.7)
        add("gasp", s_gasp, 0.7)
        add("flare_ignite", s_flare_ignite, 0.6)
        add("ding", s_ding, 0.55)
        add("doors", s_doors, 0.7)
        add("bang", s_bang_far, 0.85, 2)
        add("creak", s_creak, 0.55, 2)
        add("drip", s_drip, 0.35, 3)
        add("whisper", s_whisper, 0.55, 4)
        add("slam", s_door_slam, 0.8)
        add("radio", s_radio, 0.4)
        add("musicbox", s_musicbox_far, 0.4, 2)
        add("howl", s_howl, 0.9, 2, True)
        add("skitter", s_skitter, 0.75, 3, True)
        add("chitter", s_chitter, 0.8, 2, True)
        add("banish", s_banish, 0.8)
        add("static", s_static_burst, 0.35)

        loops = [
            ("drone", m_drone, 0.85),
            ("tension", m_tension, 0.85),
            ("chase", m_chase, 0.9),
            ("menu", m_menu, 0.85),
            ("gameover", m_gameover, 0.85),
            ("breath", lambda: s_breath_loop(2.4, 1.0), 0.6),
            ("m_breath", s_monster_breath, 0.9),
            ("grind", s_grind_loop, 0.8),
            ("hiss", s_hiss_loop, 0.5),
            ("hum", s_hum_loop, 0.7),
        ]

        # ordered work list: the menu music and UI sounds come first so the
        # menu can start while everything else is synthesised in the
        # background (see start_background)
        work = []
        for i, (name, fn, gain) in enumerate(loops):
            work.append(("loop", name, fn, gain, 1, False, i))
        for name, fn, gain, variants, muffled in jobs:
            work.append(("sound", name, fn, gain, variants, muffled, None))
        first = [w for w in work if w[1] in ("menu", "click", "paper")]
        rest = [w for w in work if w not in first]
        self._muffle = muffle
        self._total = sum(w[4] for w in work)
        self._done = 0
        self._rest = rest
        for item in first:
            self._run(item, progress)

    def _run(self, item, progress=None):
        kind, name, fn, gain, variants, muffled, index = item
        if kind == "loop":
            data = np.asarray(fn(), dtype=np.float64)
            # de-click: bend the last few ms so the end meets the start
            k = min(len(data) // 4, 600)
            ramp = np.linspace(0.0, 1.0, k)
            delta = data[0] - data[-1]
            if data.ndim == 1:
                data[-k:] += delta * ramp
            else:
                data[-k:] += delta[None, :] * ramp[:, None]
            sound = self.make(data, gain)
            rate = 0.6 if name in ("drone", "menu", "gameover") else 2.0
            self.loops[name] = Loop(pygame.mixer.Channel(index), sound, rate)
            self._done += 1
        else:
            normal = []
            soft = []
            for _ in range(variants):
                data = fn()
                normal.append(self.make(data, gain))
                if muffled:
                    soft.append(self.make(self._muffle(data), gain * 0.8))
                self._done += 1
            if muffled:
                self.sounds[name + "_m"] = soft
            self.sounds[name] = normal
        if progress:
            progress(self._done / self._total)

    @property
    def progress(self):
        if not self.enabled:
            return 1.0
        return self._done / max(1, self._total)

    @property
    def ready(self):
        return not self.enabled or self._done >= self._total

    def start_background(self):
        """Synthesise the remaining sounds on a worker thread."""
        if not self.enabled:
            return
        import threading

        def work():
            for item in list(self._rest):
                try:
                    self._run(item)
                except Exception as exc:  # keep the game alive regardless
                    print("audio:", item[1], exc)
                    self._done += item[4]
            self._rest = []

        threading.Thread(target=work, daemon=True).start()

    def build_all(self):
        """Synchronous build of everything (used by tests)."""
        for item in list(getattr(self, "_rest", [])):
            self._run(item)
        self._rest = []

    # ------------------------------------------------------------
    # one-shots
    # ------------------------------------------------------------

    def play(self, name, volume=1.0, pan=0.0, muffled=False):
        if not self.enabled:
            return None
        key = name + "_m" if muffled and (name + "_m") in self.sounds else name
        variants = self.sounds.get(key)
        if not variants:
            return None
        sound = random.choice(variants)
        channel = pygame.mixer.find_channel(True)
        if channel is None:
            return None
        volume = max(0.0, min(1.0, volume))
        a = (max(-1.0, min(1.0, pan)) + 1) * math.pi / 4
        channel.play(sound)
        channel.set_volume(volume * math.cos(a) * 1.41, volume * math.sin(a)
                           * 1.41)
        return channel

    @staticmethod
    def spatial(listener_x, listener_y, angle, x, y, ref=3.0):
        dx = x - listener_x
        dy = y - listener_y
        dist = math.hypot(dx, dy)
        rel = math.atan2(dy, dx) - angle
        rel = (rel + math.pi) % (2 * math.pi) - math.pi
        pan = math.sin(rel) * min(1.0, dist / 1.5)
        behind = abs(rel) > math.pi / 2
        vol = 1.0 / (1.0 + (dist / ref) ** 2)
        if behind:
            vol *= 0.8
        return vol, pan, dist

    def play_at(self, name, listener, x, y, base=1.0, occluded=False,
                ref=3.0, max_dist=40.0):
        vol, pan, dist = self.spatial(listener.x, listener.y, listener.angle,
                                      x, y, ref)
        if dist > max_dist:
            return None
        if occluded:
            vol *= 0.55
        return self.play(name, base * vol, pan, muffled=occluded)

    # ------------------------------------------------------------
    # loops
    # ------------------------------------------------------------

    def set_loop(self, name, volume, pan=0.0, rate=None):
        loop = self.loops.get(name)
        if loop is None:
            return
        loop.target = max(0.0, min(1.0, volume))
        loop.pan = pan
        if rate is not None:
            loop.rate = rate

    def update(self, dt):
        for loop in list(self.loops.values()):
            loop.volume += (loop.target - loop.volume) * min(1.0,
                                                             dt * loop.rate)
            if loop.volume < 0.003 and loop.target == 0.0:
                if loop.playing:
                    loop.channel.stop()
                    loop.playing = False
                loop.volume = 0.0
                continue
            if not loop.playing:
                loop.channel.play(loop.sound, loops=-1)
                loop.playing = True
            a = (loop.pan + 1) * math.pi / 4
            loop.channel.set_volume(loop.volume * math.cos(a) * 1.41,
                                    loop.volume * math.sin(a) * 1.41)

    def silence(self, instant=False):
        for loop in list(self.loops.values()):
            loop.target = 0.0
            if instant:
                loop.volume = 0.0
                loop.channel.stop()
                loop.playing = False

    def pause(self):
        if self.enabled:
            pygame.mixer.pause()

    def unpause(self):
        if self.enabled:
            pygame.mixer.unpause()

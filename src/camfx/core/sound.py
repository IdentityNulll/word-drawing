"""Generated sound for gojo.py: every sound is made from sine waves and noise in code (no audio files).

    synth = Synth()
    synth.levels["blue"] = 0.8     # orb hums follow these (0..1), set them every frame
    synth.play(synth.boom)         # one-shot sounds
    synth.close()

Sound runs in its own thread (sounddevice calls _callback ~86 times a second for 512 samples).
Level changes are ramped over each block so nothing clicks. If there is no sound device the app
still works, silently (synth.error says why).
"""

import threading

import numpy as np

SR = 44100
BLOCK = 512


def _sweep(f0: float, f1: float, seconds: float) -> np.ndarray:
    """Phase of a sine sliding from f0 to f1 Hz (exponential, like a falling 'boom')."""
    n = int(SR * seconds)
    f = f0 * (f1 / f0) ** np.linspace(0, 1, n)
    return 2 * np.pi * np.cumsum(f) / SR


def _lowpass(x: np.ndarray, taps: int) -> np.ndarray:
    return np.convolve(x, np.ones(taps) / taps, mode="same")


class Synth:
    def __init__(self) -> None:
        # continuous sounds, 0..1, set by the app every frame:
        #   blue / red / purple: Gojo orbs;  drone: Sandevistan heartbeat;  motion: wind-swish of movement
        self.levels = {"blue": 0.0, "red": 0.0, "purple": 0.0, "drone": 0.0, "motion": 0.0}
        self._cur = dict(self.levels)
        self.volume = 0.7
        self.enabled = True
        self._phase = np.zeros(12)
        self._noise_tail = np.zeros(64)  # carries the motion-noise filter across blocks
        self._shots: list = []
        self._lock = threading.Lock()
        self._rng = np.random.default_rng()
        self.boom = self._make_boom() * 1.4  # louder: it saturates a little, like a real boom
        self.whoosh = self._make_whoosh()
        self.slow_in = self._make_slow_in()
        self.slow_out = self._make_slow_out()
        self.error = None
        try:
            import sounddevice as sd
            self._stream = sd.OutputStream(samplerate=SR, channels=1, dtype="float32", blocksize=BLOCK,
                                           latency="low", callback=self._callback)
            self._stream.start()
        except Exception as e:  # no PortAudio / no device: run silent
            self._stream = None
            self.error = str(e)

    # --- one-shot sounds -------------------------------------------------------------------------

    def _make_boom(self) -> np.ndarray:
        n = int(SR * 2.0)
        t = np.arange(n) / SR
        sub = np.sin(_sweep(120, 30, 2.0)) * np.exp(-t * 1.6)          # deep falling thump
        rumble = _lowpass(self._rng.normal(0, 1, n), 60) * 3 * np.exp(-t * 2.2)
        crack = self._rng.normal(0, 1, n) * np.exp(-t * 40)              # the initial crack
        buf = 0.9 * sub + 0.7 * rumble + 0.35 * crack
        return (buf / np.abs(buf).max() * 0.95).astype(np.float32)

    def _make_whoosh(self) -> np.ndarray:
        n = int(SR * 0.6)
        t = np.arange(n) / SR
        noise = self._rng.normal(0, 1, n)
        airy = (noise - _lowpass(noise, 8)) * np.exp(-t * 7)              # hissy part
        tone = np.sin(_sweep(380, 90, 0.6)) * np.exp(-t * 6)
        buf = 0.6 * airy + 0.6 * tone
        return (buf / np.abs(buf).max() * 0.7).astype(np.float32)

    def _make_slow_in(self) -> np.ndarray:
        """Time stops: a rush that sucks in, then a deep falling 'whoooom' with a thump."""
        rush_n, tail_n = int(SR * 0.35), int(SR * 1.6)
        t = np.arange(rush_n) / SR
        noise = self._rng.normal(0, 1, rush_n)
        rush = (noise - _lowpass(noise, 6)) * (t / t[-1]) ** 3                      # reverse-swell hiss
        t2 = np.arange(tail_n) / SR
        fall = np.sin(_sweep(260, 32, 1.6)) * np.exp(-t2 * 1.4)                      # pitch dropping away
        sub = np.sin(2 * np.pi * 45 * t2) * np.exp(-t2 * 4)                          # thump
        rumble = _lowpass(self._rng.normal(0, 1, tail_n), 80) * 4 * np.exp(-t2 * 2)
        buf = np.concatenate([0.5 * rush, 0.8 * fall + 0.7 * sub + 0.4 * rumble])
        return (buf / np.abs(buf).max() * 0.95).astype(np.float32)

    def _make_slow_out(self) -> np.ndarray:
        """Time restarts: a quick rising sweep and a bright snap."""
        n = int(SR * 0.55)
        t = np.arange(n) / SR
        rise = np.sin(_sweep(45, 700, 0.55)) * np.minimum(1, t * 8) * np.exp(-np.maximum(0, t - 0.4) * 25)
        noise = self._rng.normal(0, 1, n)
        snap = (noise - _lowpass(noise, 4)) * np.exp(-np.abs(t - 0.42) * 60)
        buf = 0.8 * rise + 0.6 * snap
        return (buf / np.abs(buf).max() * 0.8).astype(np.float32)

    def play(self, buf: np.ndarray) -> None:
        with self._lock:
            self._shots.append([buf, 0])

    # --- the audio thread ---------------------------------------------------------------------------

    def _osc(self, i: int, freq, n: int) -> np.ndarray:
        """Phase for oscillator i, continuing smoothly from the last block (no clicks)."""
        ph = self._phase[i] + np.cumsum(2 * np.pi * np.broadcast_to(freq, (n,)) / SR)
        self._phase[i] = ph[-1] % (2 * np.pi)
        return ph

    def _ramp(self, name: str, n: int) -> np.ndarray:
        a = self._cur[name]
        b = float(self.levels[name]) if self.enabled else 0.0
        self._cur[name] = b
        return a + (b - a) * np.linspace(0, 1, n, endpoint=False)

    def _callback(self, outdata, frames, _time, _status) -> None:
        try:
            out = np.zeros(frames)
            blue, red, purple = self._ramp("blue", frames), self._ramp("red", frames), self._ramp("purple", frames)
            if blue.max() > 1e-3:  # Blue: deep, wobbling hum
                wobble = 0.7 + 0.3 * np.sin(self._osc(2, 4.5, frames))
                out += blue * wobble * (0.55 * np.sin(self._osc(0, 65, frames)) + 0.25 * np.sin(self._osc(1, 131, frames)))
            if red.max() > 1e-3:  # Red: buzzing, crackling
                saw = 2 * ((self._osc(3, 98, frames) / (2 * np.pi)) % 1) - 1
                crackle = (self._rng.random(frames) < 0.006) * self._rng.uniform(-1, 1, frames)
                out += red * (0.2 * saw + 0.12 * np.sin(self._osc(4, 197, frames)) + 0.7 * crackle)
            if purple.max() > 1e-3:  # Purple charging: a rising whine
                ph = self._osc(5, 80 + 520 * purple ** 2, frames)
                out += purple * (0.35 * np.sin(ph) + 0.18 * np.sin(2.01 * ph))
            drone, motion = self._ramp("drone", frames), self._ramp("motion", frames)
            if drone.max() > 1e-3:  # Sandevistan: low hum + a slow double-thump heartbeat
                beat = (self._osc(6, 1.05, frames) / (2 * np.pi)) % 1          # position in the heartbeat
                env = np.exp(-((beat - 0.05) / 0.035) ** 2) + 0.65 * np.exp(-((beat - 0.24) / 0.035) ** 2)
                hum = 0.32 * np.sin(self._osc(7, 41, frames)) + 0.12 * np.sin(self._osc(8, 82.3, frames))
                shimmer = 0.04 * np.sin(self._osc(9, 1320, frames)) * (0.5 + 0.5 * np.sin(self._osc(10, 0.3, frames)))
                out += drone * (hum + 0.9 * env * np.sin(self._osc(11, 52, frames)) + shimmer)
            if motion.max() > 1e-3:  # wind-like swish that follows how fast you move
                noise = np.concatenate([self._noise_tail, self._rng.normal(0, 1, frames)])
                swish = _lowpass(noise, 14)[len(self._noise_tail):]
                self._noise_tail = noise[-len(self._noise_tail):]
                out += motion * 2.2 * swish
            with self._lock:
                for shot in self._shots:
                    buf, pos = shot
                    n = min(frames, len(buf) - pos)
                    out[:n] += buf[pos:pos + n]
                    shot[1] += n
                self._shots = [s for s in self._shots if s[1] < len(s[0])]
            vol = self.volume if self.enabled else 0.0
            outdata[:, 0] = (np.tanh(out * vol * 1.4) * 0.9).astype(np.float32)
        except Exception:
            outdata.fill(0)

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

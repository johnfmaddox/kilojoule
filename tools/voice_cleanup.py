"""Clean up a recording of speech: the same steps for every clip, so a set of
clips recorded one at a time sounds like one reading

    python tools/voice_cleanup.py TAKE.wav [-o CLIP.mp3] [--keep START END]

The steps, in order:

1. the rumble below the voice is filtered out (a high-pass at 80 Hz);
2. the speech is found: where the take is louder than the room, for longer
   than a click lasts;
3. the room's steady noise (a fan, a hiss) is measured where there's no
   speech and turned down by 12 dB everywhere;
4. the take is cut to the speech, with a fifth of a second before it and
   three tenths after, faded in and out;
5. it's brought to one loudness, -19 LUFS, measured the way broadcasters do
   (ITU-R BS.1770), so every clip is as loud as the next;
6. peaks are held under -1.5 dB of full scale.

What it couldn't do well it says: ``Cleaned.notes`` lists what a listener
should check (the microphone clipped, no speech found, a noisy room, speech
that runs to the take's edge).

It needs numpy and scipy, which kiloJoule requires. A clip is written as a
WAV file by Python alone; as MP3, Ogg or FLAC when the ``soundfile`` package
is installed (``pip install soundfile``).

tools/record_narration.py records a walkthrough's steps, or a deck's slides, and puts each take
through this.
"""

import argparse
import io
import sys
import wave
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path

import numpy as np
from scipy import ndimage, signal


@dataclass
class Settings:
    """How a take is cleaned; the same for every clip of a walkthrough"""

    highpass: float = 80.0  # Hz: below it is rumble, not voice
    reduce: float = 12.0  # dB the room's steady noise is turned down by; 0 leaves it
    lead: float = 0.20  # seconds kept before the speech
    tail: float = 0.30  # seconds kept after it
    loudness: float = -19.0  # LUFS, for one channel: what a podcast in mono is set to
    ceiling: float = -1.5  # dB of full scale no peak goes over
    rate: int = 32000  # the clip's samples a second: speech needs no more


@dataclass
class Cleaned:
    """A cleaned take: its samples, the part of the take they are, and what to check"""

    samples: np.ndarray  # one channel, -1 to 1
    rate: int
    length: float  # the take's, in seconds
    start: float  # the part kept, in seconds of the take
    end: float
    found: tuple  # the part the speech was found in, with its margins: (start, end)
    manual: bool  # the part kept was given, not found
    room: float  # the room's noise, dB of full scale, in the voice's band
    voice: float  # the speech's level, likewise
    gain: float  # dB the clip was raised by to reach its loudness
    notes: list = field(default_factory=list)

    @property
    def seconds(self):
        return len(self.samples) / self.rate


def _levels(samples, rate):
    """The take's level every 10 ms in the band a voice is in (dB of full scale), smoothed
    over a tenth of a second so that a click isn't taken for a word; and the 10 ms in samples"""
    hop = max(rate // 100, 1)
    band = signal.butter(2, [200, min(3800, 0.45 * rate)], "bandpass", fs=rate, output="sos")
    power = signal.sosfilt(band, samples) ** 2
    frames = len(power) // hop
    if frames < 3:
        return np.full(max(frames, 1), -120.0), hop
    mean = power[:frames * hop].reshape(frames, hop).mean(axis=1)
    mean = ndimage.uniform_filter1d(mean, 3, mode="nearest")  # 30 ms windows
    return ndimage.median_filter(10 * np.log10(mean + 1e-12), size=11, mode="nearest"), hop


def _runs(mask):
    """Where a mask is on, as (first, one past the last) pairs"""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return list(zip(edges[::2], edges[1::2]))


def speech(samples, rate):
    """Where the speech is: a mask for every 10 ms, the 10 ms in samples, the room's level and the voice's

    The mask is all off when no speech is found: the take is no louder
    anywhere than the room is."""
    levels, hop = _levels(samples, rate)
    room, voice = float(np.percentile(levels, 10)), float(levels.max())
    if voice - room < 10 or voice < -70:
        return np.zeros(len(levels), bool), hop, room, voice
    # above the room by a clear margin, and never so high that quiet syllables are lost
    threshold = min(max(room + 8, voice - 30), voice - 15)
    mask = levels > threshold
    for first, last in _runs(~mask):  # a pause inside a sentence isn't its end
        if last - first < 35 and first > 0 and last < len(mask):
            mask[first:last] = True
    for first, last in _runs(mask):  # a cough, a chair, a key: too short to be said
        if last - first < 12:
            mask[first:last] = False
    return mask, hop, room, voice


def _quieter(samples, rate, mask, hop, reduce):
    """The take with the room's steady noise turned down by ``reduce`` dB

    The noise is measured where the mask says there's no speech. Each part of
    the spectrum that isn't clearly above it is turned down; the parts that
    are, the voice, are left as they were."""
    size = int(0.04 * rate) // 2 * 2
    if reduce <= 0 or len(samples) < 4 * size:
        return samples
    step = size // 4
    _, _, spectrum = signal.stft(samples, rate, nperseg=size, noverlap=size - step, boundary="zeros")
    level = 20 * np.log10(np.abs(spectrum) + 1e-10)
    # a frame is noise when it's a tenth of a second clear of any speech
    near = ndimage.binary_dilation(mask, iterations=10) if mask.any() else mask
    at = np.clip((np.arange(level.shape[1]) * step) // hop, 0, len(mask) - 1)
    quiet = ~near[at]
    if quiet.sum() * step >= 0.25 * rate:
        floor, spread = level[:, quiet].mean(axis=1), level[:, quiet].std(axis=1)
    else:  # speech from edge to edge: the quietest tenth of each band stands for the room
        floor, spread = np.percentile(level, 10, axis=1), np.full(level.shape[0], 3.0)
    above = (level > (floor + 1.5 * spread + 3)[:, None]).astype(float)
    # smoothed over 300 Hz and 50 ms, twice, so the turning down has no edges to hear
    across = (max(int(300 / (rate / size)), 1) | 1, max(int(0.05 * rate / step), 1) | 1)
    above = ndimage.uniform_filter(ndimage.uniform_filter(above, across, mode="nearest"), across, mode="nearest")
    least = 10 ** (-reduce / 20)
    _, cleaned = signal.istft(spectrum * (least + (1 - least) * above), rate, nperseg=size,
                              noverlap=size - step, boundary=True)
    return cleaned[:len(samples)] if len(cleaned) >= len(samples) else np.pad(cleaned, (0, len(samples) - len(cleaned)))


def loudness(samples, rate):
    """A recording's loudness in LUFS, as ITU-R BS.1770 measures one channel"""
    def section(b, a):
        return np.array([*b, *a]) / a[0]

    def turn(frequency, q):
        w = 2 * np.pi * frequency / rate
        return np.cos(w), np.sin(w) / (2 * q)

    # the weighting: a shelf that lifts what's above 1.5 kHz by 4 dB, then a high-pass at 38 Hz
    a = 10 ** (4.0 / 40)
    cos, alpha = turn(1500.0, 1 / np.sqrt(2))
    root = 2 * np.sqrt(a) * alpha
    shelf = section([a * ((a + 1) + (a - 1) * cos + root), -2 * a * ((a - 1) + (a + 1) * cos),
                     a * ((a + 1) + (a - 1) * cos - root)],
                    [(a + 1) - (a - 1) * cos + root, 2 * ((a - 1) - (a + 1) * cos), (a + 1) - (a - 1) * cos - root])
    cos, alpha = turn(38.0, 0.5)
    high = section([(1 + cos) / 2, -(1 + cos), (1 + cos) / 2], [1 + alpha, -2 * cos, 1 - alpha])
    weighted = signal.sosfilt(np.vstack([shelf, high]), samples) ** 2
    block, step = int(0.4 * rate), int(0.1 * rate)
    if len(weighted) < block:
        return -0.691 + 10 * np.log10(weighted.mean() + 1e-12) if len(weighted) else -120.0
    sums = np.concatenate(([0.0], np.cumsum(weighted)))
    starts = np.arange(0, len(weighted) - block + 1, step)
    power = (sums[starts + block] - sums[starts]) / block
    heard = power[-0.691 + 10 * np.log10(power + 1e-12) > -70]  # silence doesn't count
    if not len(heard):
        return -120.0
    gate = -0.691 + 10 * np.log10(heard.mean()) - 10  # nor what's far below the rest
    kept = heard[-0.691 + 10 * np.log10(heard) > gate]
    return float(-0.691 + 10 * np.log10(kept.mean()))


def _held(samples, rate, ceiling):
    """The samples with their peaks held under ``ceiling`` (dB of full scale), turned down
    around each peak over 5 ms either side so the turning down isn't heard"""
    top = 10 ** (ceiling / 20)
    size = np.abs(samples)
    if not len(size) or size.max() <= top:
        return samples
    gain = np.minimum(1.0, top / np.maximum(size, 1e-9))
    span = max(int(0.005 * rate), 1) * 2 + 1
    gain = ndimage.minimum_filter1d(gain, span, mode="nearest")
    return samples * ndimage.uniform_filter1d(gain, span, mode="nearest")


def clean(samples, rate, settings=None, keep=None):
    """A take cleaned: filtered, quieter in its noise, cut to its speech, at one loudness

    ``samples`` is one channel, or several as columns, between -1 and 1.
    ``keep`` is (start, end) in seconds when the part to keep is chosen by
    hand; without it the speech is found."""
    settings = settings or Settings()
    samples = np.asarray(samples, dtype=float)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    length = len(samples) / rate
    notes = []
    if not len(samples):
        return Cleaned(np.zeros(0), settings.rate, 0.0, 0.0, 0.0, (0.0, 0.0), False, -120.0, -120.0, 0.0,
                       ["The take is empty."])
    full = int((np.abs(samples) >= 0.999).sum())
    if full > 3:
        notes.append(f"The microphone clipped ({full} samples at full scale). Record it again, further from "
                     "the microphone or with its level lower.")
    samples = samples - samples.mean()
    if settings.highpass > 0:
        samples = signal.sosfiltfilt(signal.butter(4, settings.highpass, "highpass", fs=rate, output="sos"), samples)

    mask, hop, room, voice = speech(samples, rate)
    runs = _runs(mask)
    if runs:
        said = (runs[0][0] * hop / rate, runs[-1][1] * hop / rate)
        found = (float(max(said[0] - settings.lead, 0.0)), float(min(said[1] + settings.tail, length)))
        if said[0] < 0.05:
            notes.append("The speech starts with the take: its first word may be cut short.")
        if said[1] > length - 0.05:
            notes.append("The speech runs to the take's end: its last word may be cut short.")
        if voice - room < 20:
            notes.append(f"The speech is only {voice - room:.0f} dB above the room's noise. Closer to the "
                         "microphone, or a quieter room, records better.")
    else:
        found = (0.0, length)
        notes.append("No speech was found in this take, so none of it was cut away.")
    start, end = found
    if keep is not None:
        start, end = float(max(min(keep[0], length), 0.0)), float(max(min(keep[1], length), 0.0))
        if end - start < 0.05:
            start, end = found

    samples = _quieter(samples, rate, mask, hop, settings.reduce)
    part = samples[int(start * rate):int(end * rate)]

    gain = 0.0
    if runs or keep is not None:
        heard = loudness(part, rate)
        if heard > -70:
            gain = float(np.clip(settings.loudness - heard, -40, 40))
            part = part * 10 ** (gain / 20)
    part = _held(part, rate, settings.ceiling)
    if rate != settings.rate and len(part):
        common = gcd(rate, settings.rate)
        part = signal.resample_poly(part, settings.rate // common, rate // common)
        part = _held(part, settings.rate, settings.ceiling)
    # faded in and out, so neither edge is a click
    for count, ramp in ((int(0.015 * settings.rate), False), (int(0.04 * settings.rate), True)):
        count = min(count, len(part) // 2)
        if count:
            fade = np.sin(np.linspace(0, np.pi / 2, count)) ** 2
            if ramp:
                part[-count:] *= fade[::-1]
            else:
                part[:count] *= fade
    return Cleaned(part, settings.rate, length, start, end, found, keep is not None and (start, end) != found,
                   room, voice, gain, notes)


def read(source):
    """A recording as (samples, rate): a path, or a WAV file's bytes

    A WAV file of whole-number samples is read by Python alone; anything
    else (MP3, Ogg, FLAC, a WAV of floats) by soundfile, if it's installed."""
    data = Path(source).read_bytes() if isinstance(source, (str, Path)) else bytes(source)
    try:
        with wave.open(io.BytesIO(data)) as file:
            width, channels, rate = file.getsampwidth(), file.getnchannels(), file.getframerate()
            frames = file.readframes(file.getnframes())
    except (wave.Error, EOFError):
        try:
            import soundfile
        except ImportError:
            raise ValueError("not a WAV file Python reads; reading other recordings needs the soundfile "
                             "package (pip install soundfile)") from None
        try:
            samples, rate = soundfile.read(io.BytesIO(data), dtype="float64", always_2d=True)
        except Exception as error:  # soundfile.LibsndfileError, and whatever else a damaged file raises
            raise ValueError(f"not a recording that can be read: {error}") from None
        return samples.mean(axis=1), rate
    if width == 1:
        samples = (np.frombuffer(frames, np.uint8).astype(float) - 128) / 128
    elif width == 3:
        raw = np.frombuffer(frames, np.uint8).reshape(-1, 3).astype(np.int32)
        whole = raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)
        samples = (whole - ((whole & 0x800000) << 1)) / 2 ** 23
    elif width in (2, 4):
        samples = np.frombuffer(frames, {2: "<i2", 4: "<i4"}[width]).astype(float) / 2 ** (8 * width - 1)
    else:
        raise ValueError(f"a WAV file with {8 * width}-bit samples isn't read")
    return samples.reshape(-1, channels).mean(axis=1), rate


def wav(samples, rate):
    """Samples as a WAV file's bytes: one channel, 16 bits"""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes((np.clip(samples, -1, 1) * 32767).round().astype("<i2").tobytes())
    return buffer.getvalue()


def kinds():
    """The kinds of file a clip can be written as here, the one to prefer first"""
    try:
        import soundfile
    except (ImportError, OSError):  # OSError: the package is there and its library isn't
        return ["wav"]
    have = soundfile.available_formats()
    return [kind for kind, name in (("mp3", "MP3"), ("ogg", "OGG"), ("wav", "WAV"), ("flac", "FLAC")) if name in have]


def write(path, samples, rate):
    """Write a clip, as the kind of file its name says: .wav, or .mp3, .ogg or .flac with soundfile"""
    path = Path(path)
    kind = path.suffix[1:].lower()
    if kind == "wav":
        path.write_bytes(wav(samples, rate))
        return path
    if kind not in kinds():
        raise ValueError(f"{path.name}: writing .{kind} needs the soundfile package (pip install soundfile); "
                         "a .wav file needs nothing")
    import soundfile

    if kind == "mp3":
        # a bit rate that changes with what's said, at a quality that keeps speech clear:
        # about 45 kbit/s at 32 kHz, a third of a megabyte a minute
        soundfile.write(path, samples, rate, format="MP3", subtype="MPEG_LAYER_III",
                        bitrate_mode="VARIABLE", compression_level=0.7)
    elif kind == "ogg":
        soundfile.write(path, samples, rate, format="OGG", subtype="VORBIS")
    else:
        soundfile.write(path, samples, rate, format="FLAC", subtype="PCM_16")
    return path


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("take", type=Path, help="the recording")
    parser.add_argument("-o", "--output", type=Path, help="the clip (default: TAKE-clean.mp3, or .wav without soundfile)")
    parser.add_argument("--keep", nargs=2, type=float, metavar=("START", "END"),
                        help="the part to keep, in seconds, in place of finding the speech")
    defaults = Settings()
    parser.add_argument("--reduce", type=float, default=defaults.reduce,
                        help=f"dB the room's noise is turned down by (default: {defaults.reduce:g}; 0 leaves it)")
    parser.add_argument("--loudness", type=float, default=defaults.loudness,
                        help=f"the clip's loudness in LUFS (default: {defaults.loudness:g})")
    args = parser.parse_args(arguments)
    try:
        samples, rate = read(args.take)
    except (OSError, ValueError) as error:
        print(f"{args.take}: {error}")
        return 1
    cleaned = clean(samples, rate, Settings(reduce=args.reduce, loudness=args.loudness), keep=args.keep)
    target = args.output or args.take.with_name(f"{args.take.stem}-clean.{kinds()[0]}")
    try:
        write(target, cleaned.samples, cleaned.rate)
    except ValueError as error:
        print(error)
        return 1
    print(f"{target}  ({target.stat().st_size / 1024:.0f} kB): {cleaned.seconds:.1f} s, "
          f"from {cleaned.start:.2f} to {cleaned.end:.2f} s of a take of {cleaned.length:.1f} s")
    for note in cleaned.notes:
        print(f"  check: {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

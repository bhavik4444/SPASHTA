"""
Dynamic mixing dataset for the ANC system.

WHY THIS REPLACES PRE-MIXED FILES
----------------------------------
The previous pipeline wrote mixtures to disk with sound_mixer.py and then had
train.py guess the clean target by RMS-normalising the original clean file.
That guess was wrong by a random per-file factor, because the mixer scaled
clean by a random weight and then peak-normalised the sum by a factor it never
logged. So the "ground truth" amplitude the network was asked to reproduce was
off by several dB in an unpredictable direction, and the error was largest
exactly where noise was loudest — at low SNR. Every amplitude-sensitive loss
(waveform L1, the gain-matching term, the asymmetric suppression penalty) was
being driven by that corrupted target. A network trained that way cannot do
better than output some hedged average gain, which is what "speech becomes
unintelligible at low SNR" sounds like.

Mixing here happens in the dataloader, so the clean target is the exact signal
that was summed into the mixture — same scale, same samples, bit-for-bit. Every
loss term below becomes meaningful, and the effective dataset size stops being
the number of files on disk: a fresh SNR, a fresh crop, a fresh noise
placement and fresh burst positions are drawn every time an item is served.

WHAT EACH ITEM LOOKS LIKE
-------------------------
    mixture:  float32 [segment], RMS normalised to `mix_rms`
    clean:    float32 [segment], the exact speech component of that mixture
    snr:      float32 scalar, the SNR actually used (sentinel 40.0 for
              speech-only items, -40.0 for noise-only items)

The mixture is normalised to a fixed RMS and the clean target is scaled by the
SAME factor, so the pair's relationship is preserved exactly while every item
arrives at a comparable loudness. That last part matters for training
stability: without it a mixture whose peak was dominated by one gunshot ends up
with speech 40 dB below full scale, and its contribution to the loss all but
vanishes compared to an easy item.

FILE LAYOUT
-----------
    <data_root>/clean/   speech recordings (any length, any sample rate)
    <data_root>/noise/   impulsive / non-stationary defence noise (gunfire,
                         artillery, blasts, vehicle passes)
    <data_root>/bg/      stationary background (wind, static, hum, engine drone)
    <data_root>/rir/     optional room impulse responses (reverb augmentation)

TRAIN / VAL / TEST SPLITS (prepare_pools, split_mode="auto")
------------------------------------------------------------
1. "dirs":  if a kind folder has train/, val/ and test/ subfolders, those are
            used as-is. scripts/prepare_data.py writes this layout from the
            datasets' OFFICIAL splits (LibriSpeech train-clean-100 / dev-clean /
            test-clean have disjoint speakers; FSD50K dev-train / dev-val /
            eval are disjoint clips). This is the only mode whose test numbers
            mean "unseen speakers and unseen noise recordings".
2. "file":  otherwise files are hashed into train/val/test by their file name
            (optionally by parent folder, so all of one speaker's files land
            together). Stable across machines and when files are added.
3. "time":  if the corpus is too small for every split to get at least one
            file (the bundled sample_data has 5 speech clips), each file is
            cut in time instead: the first 80% trains, the next 10% validates,
            the last 10% tests. No audio sample is shared between splits, but
            the SPEAKERS and noise recordings are, so numbers from this mode
            are in-distribution numbers and must be reported as such.

The previous version silently fell back to "validation = train[:1]" for small
corpora, which meant the published validation and evaluation figures were
measured on audio the model had trained on.

A 16 kHz mono int16 cache (.npy, memory-mapped) is built once on first run. After
that, serving an item costs a couple of slice reads, so you can point this at
an arbitrarily large corpus without worrying about RAM.
"""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aiff", ".aif")


# ===========================================================================
# File discovery, caching, splitting
# ===========================================================================
def list_audio_files(folder, recursive=True):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    it = folder.rglob("*") if recursive else folder.glob("*")
    return sorted(str(p) for p in it
                  if p.is_file() and p.suffix.lower() in AUDIO_EXTS)


def _cache_name(path):
    return hashlib.sha1(str(Path(path).resolve()).encode()).hexdigest()[:20] + ".npy"


def _decode_one(args):
    """Worker: decode -> mono -> resample -> int16 .npy. Returns (src, dst,
    frames) or (src, None, error)."""
    src, dst, target_sr, mono = args
    try:
        import torchaudio
        data, sr = sf.read(src, dtype="float32", always_2d=True)
        data = data[:, 0] if mono == "first" else data.mean(axis=1)
        if data.size == 0:
            raise ValueError("empty file")
        if sr != target_sr:
            t = torch.from_numpy(np.ascontiguousarray(data))
            data = torchaudio.functional.resample(t, sr, target_sr).numpy()
        data = np.ascontiguousarray(data, dtype=np.float32)
        data = data - float(data.mean())                     # remove DC
        peak = float(np.max(np.abs(data)))
        if not np.isfinite(peak) or peak < 1e-8:
            raise ValueError("silent file")
        if peak > 1.0:            # absolute scale is irrelevant: every crop is
            data = data / peak    # level-normalised at mixing time
        # int16 halves disk and page-cache use versus float32 with no audible
        # cost (the sources are 16-bit to begin with)
        np.save(dst, np.round(data * 32767.0).astype(np.int16))
        return src, str(dst), int(data.shape[0])
    except Exception as exc:                                  # noqa: BLE001
        return src, None, str(exc)


def build_cache(files, cache_dir, target_sr, rebuild=False, verbose=True,
                mono="mean", workers=None):
    """Decode, downmix to mono and resample every file to `target_sr` once,
    storing int16 .npy alongside a manifest. Returns the list of cache paths
    that decoded successfully (files that fail are reported and dropped).

    mono="first" keeps channel 0 instead of averaging (used for room impulse
    responses, where averaging the channels of a multichannel recording would
    comb-filter the response). Decoding runs in `workers` processes."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest.json"
    manifest = {}
    if manifest_path.exists() and not rebuild:
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception:
            manifest = {}

    out, todo, failed = [], [], []
    for src in files:
        dst = cache_dir / _cache_name(src)
        key = str(Path(src).resolve())
        if dst.exists() and not rebuild and key in manifest:
            out.append(str(dst))
        else:
            todo.append((src, str(dst), target_sr, mono))

    made = 0
    if todo:
        workers = workers or min(8, os.cpu_count() or 1)
        if workers > 1 and len(todo) > 16:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(workers) as ex:
                results = list(ex.map(_decode_one, todo, chunksize=16))
        else:
            results = [_decode_one(t) for t in todo]
        for src, dst, info in results:
            if dst is None:
                failed.append((src, info))
                continue
            manifest[str(Path(src).resolve())] = {"cache": Path(dst).name, "frames": info}
            out.append(dst)
            made += 1

    manifest_path.write_text(json.dumps(manifest))
    if verbose:
        msg = f"cache: {len(out)} usable file(s)"
        if made:
            msg += f", {made} newly decoded"
        if failed:
            msg += f", {len(failed)} skipped"
        print("  " + msg)
        for src, why in failed[:5]:
            print(f"    skipped {Path(src).name}: {why}")
        if len(failed) > 5:
            print(f"    ... and {len(failed) - 5} more")
    return sorted(out)


def load_cached(path, mmap=True):
    """Cached arrays are int16 (new) or float32 (caches built before Dec
    2026). Returns the raw (possibly memory-mapped) array; use as_float()."""
    return np.load(path, mmap_mode="r" if mmap else None)


def as_float(arr):
    a = np.asarray(arr)
    if a.dtype == np.int16:
        return a.astype(np.float32) / 32767.0
    return a.astype(np.float32, copy=False)


def load_name_map(cache_dir):
    """{cache_path -> original filename}. Cache files are named by a hash of
    the source path, so anything that wants to report which recording it used
    (the mixer's CSV, for instance) needs this to get back to a human name."""
    manifest_path = Path(cache_dir) / "manifest.json"
    if not manifest_path.exists():
        return {}
    try:
        manifest = json.loads(manifest_path.read_text())
    except Exception:
        return {}
    return {str(Path(cache_dir) / v["cache"]): Path(k).name
            for k, v in manifest.items() if isinstance(v, dict) and "cache" in v}


def all_name_maps(cache_dir):
    """load_name_map over every manifest under cache_dir (all kinds/splits)."""
    out = {}
    for m in Path(cache_dir).rglob("manifest.json"):
        out.update(load_name_map(m.parent))
    return out


def _hash_unit(key, salt=""):
    h = hashlib.md5((salt + key).encode()).hexdigest()
    return (int(h[:8], 16) % 100000) / 100000.0


def hash_split3(keys, val_fraction=0.1, test_fraction=0.1, salt=""):
    """Deterministic 3-way split of `keys` by hash. Returns three lists of
    indices. Stable when items are added: an existing key never moves."""
    tr, va, te = [], [], []
    for i, k in enumerate(keys):
        u = _hash_unit(k, salt)
        if u < test_fraction:
            te.append(i)
        elif u < test_fraction + val_fraction:
            va.append(i)
        else:
            tr.append(i)
    return tr, va, te


# Time-range views: a pool entry "path::a:b" means "only the fraction [a, b)
# of this file". Used by split_mode="time" for corpora too small to split by
# file. Everything that reads audio goes through _resolve_entry.
def make_view(path, a, b):
    return f"{path}::{a:.4f}:{b:.4f}"


def _resolve_entry(entry):
    if "::" in entry:
        path, rng_s = entry.rsplit("::", 1)
        a, b = (float(x) for x in rng_s.split(":"))
        return path, a, b
    return entry, 0.0, 1.0


def entry_path(entry):
    return _resolve_entry(entry)[0]


# ===========================================================================
# Signal helpers
# ===========================================================================
def rms(x, eps=1e-12):
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + eps))


def ac_rms(x):
    """RMS after removing DC, with no epsilon floor. rms() above returns
    sqrt(eps) = 1e-6 for digital silence, so a check like `rms(x) < 1e-8`
    can never fire; this is what silence checks should use."""
    x = x.astype(np.float64)
    return float(np.sqrt(np.mean((x - x.mean()) ** 2)))


_FILE_LEVEL = {}


def file_level(entry, max_seconds=60.0, sr=16000):
    """Active RMS of a cached file (first `max_seconds`), memoised per
    process. Used to reject crops that landed in a silent stretch."""
    if entry not in _FILE_LEVEL:
        path, a, b = _resolve_entry(entry)
        arr = load_cached(path)
        n0 = arr.shape[0]
        arr = arr[int(a * n0):int(b * n0)]
        _FILE_LEVEL[entry] = active_rms(as_float(arr[: int(max_seconds * sr)]), sr)
    return _FILE_LEVEL[entry]


def active_rms(x, sr, frame_ms=20.0, rel_db=-35.0, abs_floor=1e-5):
    """RMS over the speech-active portion only, roughly in the spirit of
    ITU-T P.56. Using plain whole-signal RMS to set SNR is a quiet but real
    bug: a clip that is 50% pauses reports a level ~3 dB below its actual
    speech level, so the mixture ends up several dB easier than its label
    claims, and the model is systematically under-trained at the SNRs you
    think you are training on."""
    n = max(1, int(sr * frame_ms / 1000.0))
    if x.shape[0] < n:
        return rms(x)
    usable = (x.shape[0] // n) * n
    frames = x[:usable].reshape(-1, n).astype(np.float64)
    fe = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    peak = fe.max()
    if peak < abs_floor:
        return rms(x)
    thr = max(peak * (10.0 ** (rel_db / 20.0)), abs_floor)
    sel = fe >= thr
    if not sel.any():
        return rms(x)
    return float(np.sqrt((frames[sel] ** 2).mean() + 1e-12))


def read_segment(cache_path, n_samples, rng, allow_tile=True):
    """Random contiguous crop from a cached 16 kHz mono .npy, memory-mapped.
    `cache_path` may be a time-range view (see make_view)."""
    path, a, b = _resolve_entry(cache_path)
    arr = load_cached(path)
    if a > 0.0 or b < 1.0:
        n0 = arr.shape[0]
        arr = arr[int(a * n0):int(b * n0)]
    n = arr.shape[0]
    if n == 0:
        return np.zeros(n_samples, dtype=np.float32)
    if n >= n_samples:
        start = int(rng.integers(0, n - n_samples + 1))
        return as_float(arr[start:start + n_samples])
    if not allow_tile:
        out = np.zeros(n_samples, dtype=np.float32)
        out[:n] = as_float(arr)
        return out
    reps = int(math.ceil(n_samples / n)) + 1
    buf = np.tile(as_float(arr), reps)
    start = int(rng.integers(0, max(1, buf.shape[0] - n_samples)))
    return buf[start:start + n_samples].astype(np.float32)


def tilt_filter(x, a):
    """One-pole spectral tilt: y[n] = x[n] - a*x[n-1]. a>0 brightens, a<0
    darkens. Cheap stand-in for microphone/channel colouration."""
    if abs(a) < 1e-4:
        return x
    y = np.empty_like(x)
    y[0] = x[0]
    y[1:] = x[1:] - a * x[:-1]
    return y


def apply_rir(x, rir, sr, early_ms=50.0):
    """Convolve `x` with a room impulse response.

    Returns (reverberant, early): `reverberant` is what a microphone in that
    room picks up and goes into the mixture; `early` keeps only the direct
    path plus the first `early_ms` of reflections and is used as the training
    target. This is the DNS-Challenge convention: the model learns to remove
    late reverberation (which smears consonants) but is not asked to undo the
    early reflections that every real voice has and that listeners do not
    perceive as reverb."""
    from scipy.signal import fftconvolve
    rir = np.asarray(rir, dtype=np.float32)
    if rir.size < 2:
        return x, x
    peak = int(np.argmax(np.abs(rir)))
    rir = rir[max(0, peak - int(0.0025 * sr)):]          # drop silent lead-in
    rir = rir / (np.max(np.abs(rir)) + 1e-9)
    cut = int(np.argmax(np.abs(rir))) + int(early_ms * sr / 1000.0)
    early_rir = rir[:max(cut, 1)]
    n = x.shape[0]
    rev = fftconvolve(x, rir)[:n].astype(np.float32)
    early = fftconvolve(x, early_rir)[:n].astype(np.float32)
    return rev, early


def place_bursts(source, out_len, rng, n_bursts, min_ms=120, max_ms=1200,
                 sr=16000, gain_jitter_db=6.0, loud_rel_db=-20.0):
    """Scatter short excerpts of `source` at random positions in a silent
    buffer, with short fades and per-burst gain jitter.

    Real gunfire is sparse and peaky. Tiling a gunshot recording end to end —
    which is what the old mixer did — turns it into a continuous texture that
    behaves statistically like stationary noise, so a model trained on it never
    learns the thing it actually has to handle: a 200 ms event 20 dB above
    speech, followed by silence. Sparse placement also puts the hard decision
    (is this frame speech or blast?) at a different point in every sample.

    Excerpts start just before a loud frame of the source (within
    `loud_rel_db` of its peak). Gunshot recordings are mostly silence between
    shots; picking the excerpt start uniformly at random often grabbed a
    stretch of nothing, which was counted as a "burst" but added no noise."""
    out = np.zeros(out_len, dtype=np.float32)
    if source.shape[0] < 32 or n_bursts <= 0:
        return out
    hop = max(1, int(0.01 * sr))
    nfr = source.shape[0] // hop
    loud = np.array([], dtype=np.int64)
    if nfr > 0:
        fe = np.sqrt((source[:nfr * hop].reshape(nfr, hop).astype(np.float64) ** 2)
                     .mean(axis=1) + 1e-20)
        loud = np.flatnonzero(fe >= fe.max() * 10.0 ** (loud_rel_db / 20.0))
    for _ in range(n_bursts):
        dur = int(rng.integers(int(min_ms * sr / 1000), int(max_ms * sr / 1000) + 1))
        dur = min(dur, out_len, source.shape[0])
        if dur < 32:
            continue
        if loud.size:
            onset = int(loud[int(rng.integers(0, loud.size))]) * hop
            lead = int(rng.integers(0, max(1, int(0.03 * sr))))   # up to 30 ms pre-roll
            s_src = int(np.clip(onset - lead, 0, source.shape[0] - dur))
        else:
            s_src = int(rng.integers(0, source.shape[0] - dur + 1))
        s_dst = int(rng.integers(0, out_len - dur + 1))
        seg = source[s_src:s_src + dur].copy()
        seg -= seg.mean()

        fade = min(64, dur // 8)
        if fade > 1:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            seg[:fade] *= ramp
            seg[-fade:] *= ramp[::-1]

        g = 10.0 ** (float(rng.uniform(-gain_jitter_db, gain_jitter_db)) / 20.0)
        out[s_dst:s_dst + dur] += seg * g
    return out


# ===========================================================================
# Dynamic mixing
# ===========================================================================
class DynamicMixDataset(Dataset):
    """Mixes a fresh (mixture, clean) pair on every __getitem__.

    Set deterministic=True for validation: the RNG is seeded from the item
    index, so the same index always yields the same mixture and validation
    loss is comparable across epochs and across runs.
    """

    def __init__(self, clean_files, noise_files, bg_files,
                 sample_rate=16000, segment_seconds=4.0, length=8000,
                 snr_min=-15.0, snr_max=20.0, hard_frac=0.45, hard_span=10.0,
                 p_speech_only=0.06, p_noise_only=0.06,
                 n_noise_range=(1, 2), n_bg_range=(0, 2),
                 p_burst=0.55, burst_range=(1, 5),
                 bg_rel_db=(-15.0, 0.0),
                 speech_level_db=(-28.0, -16.0), mix_rms=0.1,
                 p_speech_tilt=0.3, p_noise_tilt=0.5, p_clip=0.04,
                 rir_files=(), p_reverb=0.0, p_noise_reverb=0.0,
                 require_interference=False,
                 deterministic=False, seed=1234, return_meta=False):
        self.clean_files = list(clean_files)
        self.noise_files = list(noise_files)
        self.bg_files = list(bg_files)
        self.rir_files = list(rir_files)
        self.p_reverb = p_reverb if self.rir_files else 0.0
        self.p_noise_reverb = p_noise_reverb if self.rir_files else 0.0
        # evaluation sets must never contain "mixtures" with nothing mixed in:
        # their noisy-input SI-SDR is ~150 dB and wrecks every average
        self.require_interference = require_interference
        if not self.clean_files:
            raise ValueError("no clean speech files found — check <data_root>/clean/")

        self.sr = sample_rate
        self.seg = int(round(segment_seconds * sample_rate))
        self.length = int(length)
        self.snr_min, self.snr_max = snr_min, snr_max
        self.hard_frac, self.hard_span = hard_frac, hard_span
        self.p_speech_only = p_speech_only
        self.p_noise_only = p_noise_only if (self.noise_files or self.bg_files) else 0.0
        self.n_noise_range = n_noise_range
        self.n_bg_range = n_bg_range
        self.p_burst = p_burst
        self.burst_range = burst_range
        self.bg_rel_db = bg_rel_db
        self.speech_level_db = speech_level_db
        self.mix_rms = mix_rms
        self.p_speech_tilt = p_speech_tilt
        self.p_noise_tilt = p_noise_tilt
        self.p_clip = p_clip
        self.deterministic = deterministic
        self.seed = seed
        # sound_mixer.py sets this so it can log exactly which source files went
        # into each written mixture. Keeping the mixer on this same code path is
        # deliberate: the previous pipeline had two independent implementations
        # of "what is the clean component of this mixture", and they disagreed.
        self.return_meta = return_meta

    def __len__(self):
        return self.length

    # ---------------------------------------------------------------- utils
    def _rng(self, idx):
        if self.deterministic:
            return np.random.default_rng([self.seed, idx])
        return np.random.default_rng()

    def _draw_snr(self, rng):
        """Uniform over the full range, but with `hard_frac` of the mass
        concentrated in the bottom `hard_span` dB. Uniform sampling alone
        spends most of its budget on SNRs the model already handles; the
        failures are all below 0 dB, so that is where the samples should go."""
        if rng.random() < self.hard_frac:
            return float(rng.uniform(self.snr_min, self.snr_min + self.hard_span))
        return float(rng.uniform(self.snr_min, self.snr_max))

    def _get_speech(self, rng):
        """Crop speech, retrying a few times to avoid landing on a pure pause.
        Returns (segment, source_path)."""
        best, best_lvl, best_path = None, -1.0, ""
        for _ in range(6):
            path = self.clean_files[int(rng.integers(0, len(self.clean_files)))]
            seg = read_segment(path, self.seg, rng)
            lvl = active_rms(seg, self.sr)
            if lvl > best_lvl:
                best, best_lvl, best_path = seg, lvl, path
            if lvl > 1e-3:
                break
        if best is None:
            return np.zeros(self.seg, dtype=np.float32), ""
        return best, best_path

    @staticmethod
    def _pick(rng, pool, k):
        """k distinct files when the pool allows it (the old code could put
        the same gunshot recording into one mixture twice)."""
        if k <= 0 or not pool:
            return []
        idx = rng.choice(len(pool), size=k, replace=len(pool) < k)
        return [pool[int(i)] for i in np.atleast_1d(idx)]

    def _maybe_reverb(self, sig, rng, p):
        if p <= 0.0 or rng.random() >= p:
            return sig, sig, ""
        path = self.rir_files[int(rng.integers(0, len(self.rir_files)))]
        rir = load_cached(entry_path(path))
        rev, early = apply_rir(sig, as_float(rir[: int(1.5 * self.sr)]), self.sr)
        return rev, early, path

    def _build_noise(self, rng):
        """Sum impulsive noise (sparse bursts or continuous) and stationary
        background into one interference signal at unit RMS.
        Returns (signal_or_None, provenance_dict)."""
        for attempt in range(8):
            out = self._build_noise_once(rng)
            if out[0] is not None or not self.require_interference:
                return out
        return out

    def _build_noise_once(self, rng):
        buf = np.zeros(self.seg, dtype=np.float32)
        used = False
        info = {"noise_files": [], "bg_files": [], "n_bursts": 0}

        if self.noise_files:
            lo, hi = self.n_noise_range
            k = int(rng.integers(lo, hi + 1))
            for path in self._pick(rng, self.noise_files, k):
                if rng.random() < self.p_burst:
                    src = self._read_noise(path, rng, n=self.seg * 2)
                    if src is None:
                        continue
                    nb = int(rng.integers(self.burst_range[0], self.burst_range[1] + 1))
                    sig = place_bursts(src, self.seg, rng, nb, sr=self.sr)
                    info["n_bursts"] += nb
                else:
                    sig = self._read_noise(path, rng)
                    if sig is None:
                        continue
                sig = sig - sig.mean()
                r = ac_rms(sig)
                if r < 1e-6:
                    continue
                if rng.random() < self.p_noise_tilt:
                    sig = tilt_filter(sig, float(rng.uniform(-0.4, 0.4)))
                    r = max(ac_rms(sig), 1e-8)
                if self.p_noise_reverb > 0.0:
                    sig, _, _ = self._maybe_reverb(sig, rng, self.p_noise_reverb)
                    r = max(ac_rms(sig), 1e-8)
                buf += (sig / r).astype(np.float32)
                info["noise_files"].append(path)
                used = True

        if self.bg_files:
            lo, hi = self.n_bg_range
            k = int(rng.integers(lo, hi + 1))
            for path in self._pick(rng, self.bg_files, k):
                sig = self._read_noise(path, rng)
                if sig is None:
                    continue
                sig = sig - sig.mean()
                r = ac_rms(sig)
                if rng.random() < self.p_noise_tilt:
                    sig = tilt_filter(sig, float(rng.uniform(-0.4, 0.4)))
                    r = max(ac_rms(sig), 1e-8)
                g = 10.0 ** (float(rng.uniform(*self.bg_rel_db)) / 20.0)
                buf += (sig / r * g).astype(np.float32)
                info["bg_files"].append(path)
                used = True

        if not used:
            return None, info
        r = ac_rms(buf)
        if r < 1e-6:
            return None, info
        return (buf / r).astype(np.float32), info

    def _read_noise(self, path, rng, rel_db=-40.0, tries=4, n=None):
        """Continuous crop that is not a silent stretch of the recording.
        Normalising a near-silent crop to unit RMS would amplify the file's
        hiss/quantisation floor by tens of dB and call it "noise"; worse, an
        all-zero crop used to pass the silence check (see ac_rms) and produce
        a "noisy" item that was really clean speech with a low-SNR label."""
        floor = max(1e-5, file_level(path, sr=self.sr) * 10.0 ** (rel_db / 20.0))
        sig = None
        for _ in range(tries):
            sig = read_segment(path, n or self.seg, rng)
            if ac_rms(sig) >= floor:
                return sig
        return None

    # ------------------------------------------------------------ main path
    def __getitem__(self, idx):
        rng = self._rng(idx)
        mode_roll = rng.random()
        meta = {"kind": "mixed", "clean_file": "", "noise_files": [],
                "bg_files": [], "n_bursts": 0, "clipped": 0, "rir": "",
                "peak_to_speech_db": float("nan")}

        # ---- noise-only item: target is exact silence ----
        if mode_roll < self.p_noise_only:
            noise, info = self._build_noise(rng)
            if noise is not None:
                meta.update(info)
                meta["kind"] = "noise_only"
                clean = np.zeros(self.seg, dtype=np.float32)
                mix = noise * 10.0 ** (float(rng.uniform(-26.0, -12.0)) / 20.0)
                return self._finalise(mix, clean, -40.0, meta)

        # ---- speech ----
        clean, clean_path = self._get_speech(rng)
        meta["clean_file"] = clean_path
        if rng.random() < self.p_speech_tilt:
            clean = tilt_filter(clean, float(rng.uniform(-0.3, 0.3)))

        # reverb: `speech` goes into the mixture, `clean` (direct path + early
        # reflections) is the target. Without an RIR they are the same signal.
        speech, clean, rir_path = self._maybe_reverb(clean, rng, self.p_reverb)
        meta["rir"] = rir_path

        lvl = active_rms(speech, self.sr)
        if lvl < 1e-6:
            speech = clean = np.zeros(self.seg, dtype=np.float32)
        else:
            target_lvl = 10.0 ** (float(rng.uniform(*self.speech_level_db)) / 20.0)
            g = target_lvl / lvl
            speech = (speech * g).astype(np.float32)
            clean = (clean * g).astype(np.float32)
            lvl = target_lvl

        # ---- speech-only item: nothing to remove, everything to preserve ----
        if mode_roll < self.p_noise_only + self.p_speech_only or lvl < 1e-6:
            meta["kind"] = "speech_only"
            return self._finalise(speech.copy(), clean, 40.0, meta)

        noise, info = self._build_noise(rng)
        meta.update(info)
        if noise is None:
            meta["kind"] = "speech_only"
            return self._finalise(speech.copy(), clean, 40.0, meta)

        # SNR is defined over the whole segment: speech ACTIVE level vs noise
        # RMS. For sparse bursts that means a "0 dB" item has blasts that peak
        # far above the speech, so the peak ratio is logged separately.
        snr = self._draw_snr(rng)
        noise = noise * (lvl / (10.0 ** (snr / 20.0)))
        meta["peak_to_speech_db"] = float(
            20.0 * np.log10((np.max(np.abs(noise)) + 1e-12) / lvl))
        mix = (speech + noise).astype(np.float32)

        # occasional recording-chain clipping, applied to the mixture only:
        # the target stays the undistorted speech, which is what we want the
        # model to recover
        if rng.random() < self.p_clip:
            peak = np.max(np.abs(mix)) + 1e-9
            thr = peak * float(rng.uniform(0.35, 0.8))
            mix = np.clip(mix, -thr, thr).astype(np.float32)
            meta["clipped"] = 1

        return self._finalise(mix, clean, snr, meta)

    def _finalise(self, mix, clean, snr, meta=None):
        """Scale mixture and target by the SAME factor so every item arrives at
        a comparable loudness without disturbing their relationship.

        This joint scaling is the reason the target stays exact. Anything that
        touches the mixture after the sum must touch the target identically, or
        the pair stops being a valid (input, ground truth) example."""
        r = rms(mix)
        if r > 1e-8:
            s = self.mix_rms / r
            mix = (mix * s).astype(np.float32)
            clean = (clean * s).astype(np.float32)
        mix = np.nan_to_num(mix, nan=0.0, posinf=0.0, neginf=0.0)
        clean = np.nan_to_num(clean, nan=0.0, posinf=0.0, neginf=0.0)
        out = (torch.from_numpy(np.ascontiguousarray(mix)),
               torch.from_numpy(np.ascontiguousarray(clean)),
               torch.tensor(float(snr), dtype=torch.float32))
        if self.return_meta:
            meta = meta or {}
            meta["snr_db"] = float(snr)
            return out + (meta,)
        return out


# ===========================================================================
# Fixed pre-mixed evaluation set (written by sound_mixer.py)
# ===========================================================================
class PremixedPairDataset(Dataset):
    """Reads (mixed/N.wav, target/N.wav) pairs produced by sound_mixer.py.

    sound_mixer.py now writes the exact clean component next to every mixture,
    so no reconstruction or renormalisation happens here — whatever is in
    target/ is used verbatim. That is the whole reason this is trustworthy as
    an evaluation set.
    """

    def __init__(self, root, rows, sample_rate=16000, segment_seconds=None,
                 mix_rms=0.1):
        self.root = Path(root)
        self.rows = list(rows)
        self.sr = sample_rate
        self.seg = int(round(segment_seconds * sample_rate)) if segment_seconds else None
        self.mix_rms = mix_rms

    def __len__(self):
        return len(self.rows)

    def _read(self, path):
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != self.sr:
            import torchaudio
            data = torchaudio.functional.resample(
                torch.from_numpy(np.ascontiguousarray(data)), sr, self.sr).numpy()
        return np.ascontiguousarray(data, dtype=np.float32)

    def __getitem__(self, idx):
        row = self.rows[idx]
        mix = self._read(self.root / "mixed" / row["filename"])
        clean = self._read(self.root / "target" / row["filename"])
        n = min(mix.shape[0], clean.shape[0])
        mix, clean = mix[:n], clean[:n]

        if self.seg is not None:
            if n < self.seg:
                pad = self.seg - n
                mix = np.pad(mix, (0, pad))
                clean = np.pad(clean, (0, pad))
            else:
                start = (n - self.seg) // 2          # deterministic centre crop
                mix = mix[start:start + self.seg]
                clean = clean[start:start + self.seg]

        r = rms(mix)
        if r > 1e-8:
            s = self.mix_rms / r
            mix, clean = mix * s, clean * s

        snr = float(row.get("snr_db", 0.0) or 0.0)
        return (torch.from_numpy(np.ascontiguousarray(mix.astype(np.float32))),
                torch.from_numpy(np.ascontiguousarray(clean.astype(np.float32))),
                torch.tensor(snr, dtype=torch.float32))


# ===========================================================================
# Convenience: prepare everything from a data root
# ===========================================================================
KINDS = ("clean", "noise", "bg", "rir")
SPLITS = ("train", "val", "test")


def _cache_kind(files, cache_dir, kind, sample_rate, rebuild, verbose):
    """Cache `files` and return [(cache_path, original_path)]."""
    if not files:
        return []
    cached = build_cache(files, Path(cache_dir) / kind, sample_rate,
                         rebuild=rebuild, verbose=verbose,
                         mono="first" if kind == "rir" else "mean")
    names = load_name_map(Path(cache_dir) / kind)            # cache -> basename
    by_name = {}
    for f in files:
        by_name.setdefault(Path(f).name, f)
    return [(c, by_name.get(names.get(c, ""), names.get(c, c))) for c in cached]


def prepare_pools(data_root, cache_dir, sample_rate=16000, val_fraction=0.1,
                  test_fraction=0.1, split_mode="auto", group_by_parent=False,
                  rebuild_cache=False, verbose=True):
    """Discover, cache and split the source folders (see module docstring for
    the split modes).

    Returns {"train": pools, "val": pools, "test": pools, "mode": {kind: mode}}
    where each `pools` is a dict kind -> list of cache entries.
    """
    data_root = Path(data_root)
    out = {s: {k: [] for k in KINDS} for s in SPLITS}
    out["mode"] = {}
    for kind in KINDS:
        base = data_root / kind
        has_dirs = all((base / s).is_dir() for s in SPLITS)
        mode = split_mode
        if mode == "auto":
            mode = "dirs" if has_dirs else "file"

        if mode == "dirs":
            if not has_dirs:
                raise ValueError(f"split_mode=dirs but {base} has no train/val/test folders")
            for s in SPLITS:
                files = list_audio_files(base / s)
                if verbose and files:
                    print(f"{kind}/{s}/: {len(files)} file(s)")
                out[s][kind] = [c for c, _ in _cache_kind(
                    files, Path(cache_dir) / s, kind, sample_rate, rebuild_cache, verbose)]
            out["mode"][kind] = "dirs"
            continue

        files = list_audio_files(base)
        if not files:
            continue
        if verbose:
            print(f"{kind}/: found {len(files)} file(s)")
        pairs = _cache_kind(files, cache_dir, kind, sample_rate, rebuild_cache, verbose)
        keys = [(Path(o).parent.name if group_by_parent else Path(o).name)
                for _, o in pairs]
        tr, va, te = hash_split3(keys, val_fraction, test_fraction, salt=kind)
        if kind == "rir":
            # RIRs only augment training; val/test reverb comes from the test
            # RIR folder when the dirs layout is used
            tr, va, te = list(range(len(pairs))), [], []
        if mode == "file" and kind != "rir" and not (tr and va and te):
            if split_mode == "file":
                raise ValueError(
                    f"{kind}/ has {len(pairs)} file(s): too few for a file-level "
                    f"train/val/test split. Add data, use split_mode='time' "
                    f"(in-distribution only), or use the dirs layout.")
            mode = "time"
        if mode == "time" and kind != "rir":
            a = 1.0 - val_fraction - test_fraction
            b = 1.0 - test_fraction
            out["train"][kind] = [make_view(c, 0.0, a) for c, _ in pairs]
            out["val"][kind] = [make_view(c, a, b) for c, _ in pairs]
            out["test"][kind] = [make_view(c, b, 1.0) for c, _ in pairs]
            if verbose:
                print(f"  split: TIME split ({a:.0%}/{b - a:.0%}/{1 - b:.0%} of every "
                      f"file). Val/test share speakers and noise recordings with "
                      f"training, so their scores are in-distribution only.")
        else:
            out["train"][kind] = [pairs[i][0] for i in tr]
            out["val"][kind] = [pairs[i][0] for i in va]
            out["test"][kind] = [pairs[i][0] for i in te]
            if verbose:
                print(f"  split: {len(tr)} train / {len(va)} val / {len(te)} test "
                      f"(by {'parent folder' if group_by_parent else 'file name'})")
        out["mode"][kind] = mode
    return out
"""
No-reference speech quality (DNSMOS P.835) for recordings that have no clean
reference, i.e. real-world audio.

PESQ, STOI and SI-SDR all need the clean speech that went into the mixture.
For a real field recording there is no such thing, so the only objective
numbers available are non-intrusive ones. DNSMOS P.835 is Microsoft's
neural predictor of the ITU-T P.835 listening test and gives three scores on
a 1-5 scale:

    SIG   speech signal quality (how natural / undistorted the speech is)
    BAK   background quality (how unobtrusive the remaining noise is)
    OVRL  overall quality

Treat these as rough indicators: DNSMOS was trained on office/home noise, not
gunfire, and it is known to reward aggressive suppression on BAK. Report it
next to listening, not instead of it.

The ONNX model (about 1.2 MB) is downloaded on first use from the official
DNS-Challenge repository. The post-processing polynomials are copied from
the official `dnsmos_local.py` (non-personalised variant).
"""
import os
import urllib.request
from pathlib import Path

import numpy as np

MODEL_URL = ("https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/"
             "DNSMOS/DNSMOS/sig_bak_ovr.onnx")
SR = 16000
INPUT_LENGTH = 9.01

_P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
_P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
_P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])


def default_model_path():
    return Path(os.environ.get("DNSMOS_MODEL",
                               Path.home() / ".cache" / "spashta" / "sig_bak_ovr.onnx"))


class DNSMOS:
    def __init__(self, model_path=None):
        import onnxruntime as ort
        path = Path(model_path) if model_path else default_model_path()
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading DNSMOS model to {path}")
            urllib.request.urlretrieve(MODEL_URL, path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), so,
                                         providers=["CPUExecutionProvider"])

    def __call__(self, audio):
        """audio: float32 mono at 16 kHz. Returns dict with SIG, BAK, OVRL."""
        audio = np.asarray(audio, dtype=np.float32)
        if audio.size == 0:
            return {"SIG": None, "BAK": None, "OVRL": None}
        n = int(INPUT_LENGTH * SR)
        while audio.shape[0] < n:
            audio = np.concatenate([audio, audio])
        hops = int(np.floor(audio.shape[0] / SR) - INPUT_LENGTH) + 1
        sig, bak, ovr = [], [], []
        for i in range(max(hops, 1)):
            seg = audio[i * SR: i * SR + n]
            if seg.shape[0] < n:
                continue
            s, b, o = self.sess.run(None, {"input_1": seg[None, :]})[0][0]
            sig.append(_P_SIG(s))
            bak.append(_P_BAK(b))
            ovr.append(_P_OVR(o))
        return {"SIG": float(np.mean(sig)), "BAK": float(np.mean(bak)),
                "OVRL": float(np.mean(ovr))}

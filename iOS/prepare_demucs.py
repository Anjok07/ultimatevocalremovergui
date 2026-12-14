"""Export HTDemucs with its complex transforms handled by Accelerate on device."""
import hashlib
from pathlib import Path
import sys
import urllib.request

import coremltools as ct
import numpy as np
import torch

from uvr6.archs.demucs.states import load_model

folder = Path(__file__).parent / "Generated"
folder.mkdir(exist_ok=True)
name = "5c90dfd2-34c22ccb.th"
checkpoint = Path(sys.argv[1]) if len(sys.argv) > 1 else folder / name
if len(sys.argv) == 1 and not checkpoint.exists():
    urllib.request.urlretrieve("https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/" + name, checkpoint)
if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd":
    raise ValueError("Unexpected HTDemucs checkpoint")


class MobileDemucs(torch.nn.Module):
    def __init__(self):
        super().__init__()
        net = self.net = load_model(checkpoint).eval()
        assert net.sources == ["drums", "bass", "other", "vocals", "guitar", "piano"] and net.cac
        net.use_train_segment = False
        net._spec = lambda mix: self.spectrum
        net._magnitude = lambda z: z
        net._mask = lambda z, estimates: estimates
        net._ispec = self.capture

    def capture(self, estimates, length):
        self.estimates = estimates
        return 0

    def forward(self, audio, spectrum):
        self.spectrum = spectrum
        waveform = self.net(audio)
        return waveform, self.estimates


frames = 160
inputs = [ct.TensorType(name="audio", shape=(1, 2, frames * 1024)),
          ct.TensorType(name="spectrum", shape=(1, 4, 2048, frames))]
torch.backends.mha.set_fastpath_enabled(False)
with torch.no_grad():
    traced = torch.jit.trace(MobileDemucs().eval(), tuple(torch.zeros(*item.shape.shape) for item in inputs),
                             check_trace=False)
model = ct.convert(traced, inputs=inputs, minimum_deployment_target=ct.target.iOS17,
                   outputs=[ct.TensorType(name=k, dtype=np.float32) for k in ("waveform", "estimates")],
                   skip_model_load=True)
model.save(str(folder / "Demucs6.mlpackage"))

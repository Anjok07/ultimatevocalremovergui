"""Convert the verified desktop Inst HQ 5 checkpoint into a fixed-shape Core ML model."""
import hashlib
from pathlib import Path
import sys
import urllib.request

import coremltools as ct
import onnx
import numpy as np
from onnx2pytorch import ConvertModel
import torch

folder = Path(__file__).parent / "Generated"
folder.mkdir(exist_ok=True)
name = "UVR-MDX-NET-Inst_HQ_5.onnx"
checkpoint = Path(sys.argv[1]) if len(sys.argv) > 1 else folder / name
if len(sys.argv) == 1 and not checkpoint.exists():
    urllib.request.urlretrieve("https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/" + name, checkpoint)
if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != "811cb24095d865763752310848b7ec86aeede0626cb05749ab35350e46897000":
    raise ValueError("Unexpected Inst HQ 5 checksum")
shape = (1, 4, 2560, 256)
network = ConvertModel(onnx.load(checkpoint)).eval()
with torch.no_grad():
    traced = torch.jit.trace(network, torch.zeros(shape), check_trace=False)
model = ct.convert(traced, inputs=[ct.TensorType(name="spectrum", shape=shape, dtype=np.float32)],
                   outputs=[ct.TensorType(name="instrumental", dtype=np.float32)], minimum_deployment_target=ct.target.iOS17,
                   skip_model_load=True)
model.save(str(folder / "InstHQ5.mlpackage"))

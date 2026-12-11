"""Run UVR5's SeperateMDX (reference/uvr5/separate.py) on one file through the UVR5 harness.

usage: uvr5_mdx.py <uvr6 root> <model.onnx> <input> <output dir> <cpu|cuda> <json params>

The params are the model's hash table entry (primary_stem, compensate, mdx_dim_f_set,
mdx_dim_t_set, mdx_n_fft_scale_set). The output is 32 bit float, every other setting is UVR5's
default (segment size Default, overlap 0.25, no denoise), the settings UVR6 defaults to as well.
"""
import json
import os
import sys

root, model_path, input_path, output_dir, device, params = sys.argv[1:7]
sys.path.insert(0, os.path.join(root, "tests"))
sys.path.insert(0, root)
params = json.loads(params)

from uvr5_reference import harness as H  # noqa: E402

os.makedirs(output_dir, exist_ok=True)
base = os.path.splitext(os.path.basename(input_path))[0]
md = H.mdx_model_data(model_path, params["primary_stem"], compensate=float(params["compensate"]),
                      dim_f=int(params["mdx_dim_f_set"]), dim_t=int(params["mdx_dim_t_set"]),
                      n_fft=int(params["mdx_n_fft_scale_set"]), wav_type_set="32-bit Float",
                      is_gpu_conversion=(device == "cuda"))
H.run_mdx(md, H.make_process_data(output_dir, input_path, base))
print("wrote", sorted(os.listdir(output_dir)))

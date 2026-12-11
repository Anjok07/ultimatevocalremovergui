"""Vendored network definitions.

Everything under this package is model architecture code that UVR5 shipped
in lib_v5/ and demucs/. The numerics are untouched. The only edits are
import paths, the removal of pytorch_lightning as a base class (plain
nn.Module loads the same checkpoints), unused tkinter imports, and
torch.load calls that need weights_only=False for pickled packages.

Folder map (UVR5 origin in parentheses):
  vr_network   (lib_v5/vr_network)        VR architecture, v5 and v5.1 nets, band params
  mdx_net      (lib_v5/mdxnet.py, modules.py, tfc_tdf_v3.py)  MDX-Net ckpt nets, MDX23C, torch STFT
  roformer     (lib_v5/roformer)           BS-Roformer and Mel-Band Roformer, two generations each
  scnet        (lib_v5/scnet)              SCNet
  bandit       (lib_v5/bandit/core/model)  Bandit v1 (BSRNN)
  bandit_v2    (lib_v5/bandit_v2)          Bandit v2
  demucs       (demucs)                    Demucs v1 to v4 with UVR progress hooks
  apollo       (lib_v5/apollo_model_data)  Apollo restoration

Not carried over: lib_v5/bandit_9 (training copy of bandit), roformer
*_old.py and bs_roformer_new_2.py (not referenced by separate.py),
scnet_unofficial (superseded by scnet).
"""

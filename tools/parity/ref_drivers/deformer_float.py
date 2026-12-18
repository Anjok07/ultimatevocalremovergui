"""Drive the DeFormer repository's own inference code to one 32 bit float file per stem.

usage: deformer_float.py <DeFormer checkout> <checkpoint> <input wav> <output dir> [cpu|cuda]

Everything is the package's own code, called the way its README calls it: ``load_model``,
``Separator`` (its defaults: half a window of overlap, one window per pass), ``read_audio``,
``separate`` and ``write_audio`` (FLOAT). Each stem is written as <output dir>/<stem>.wav under the
package's own stem names.
"""
import sys

tree, ckpt, src, out_dir = sys.argv[1:5]
device = sys.argv[5] if len(sys.argv) > 5 else "cpu"
sys.path.insert(0, tree)

from deformer import Separator, load_model, read_audio, write_audio  # noqa: E402

separator = Separator(load_model(ckpt, device=device))
wav, sr = read_audio(src)
for name, stem in separator.separate(wav, sr).items():
    write_audio(f"{out_dir}/{name}.wav", stem, sr)
    print("wrote", name)

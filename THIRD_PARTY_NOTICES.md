# Third party notices

Ultimate Vocal Remover 6 is free and open source. The MIT license of UVR (the file `LICENSE`) covers the UVR code only. It does not cover the libraries UVR runs on, the programs and fonts that come with it, or the networks and models it can use. Each of those belongs to its authors and has its own license.

UVR is meant to be a Swiss Army knife for audio: one free tool that brings the work of many authors together so that anyone can use it. Everything it is built on is listed here, with its authors, its license and its page. If you use UVR's code elsewhere, please credit UVR. If you use a library, a network or a model through UVR, please credit its authors and follow its license.

Models are not part of UVR. Each model you download belongs to its authors, and its license is shown in the Download Center.

In an installed copy, the license texts of the bundled libraries are in the `licenses` folder beside UVR.exe.

## Programs, runtimes and fonts

| Name | Authors | License | Page |
|---|---|---|---|
| Python | Python Software Foundation | PSF-2.0 | https://www.python.org/ |
| Qt for Python (PySide6) and Qt | The Qt Company | LGPL-3.0-only | https://www.qt.io/qt-for-python |
| PyTorch | The PyTorch Foundation and contributors | BSD-3-Clause | https://pytorch.org/ |
| NVIDIA CUDA runtime libraries and cuDNN | NVIDIA Corporation | NVIDIA Software License Agreement (not open source) | https://developer.nvidia.com/cuda-toolkit |
| AMD ROCm libraries | Advanced Micro Devices, Inc. | several, per library (see the project page) | https://www.amd.com/en/products/software/rocm.html |
| FFmpeg | The FFmpeg developers | LGPL-3.0-or-later (FFmpeg 9.0.2, build n9.0.2-57-gd838f9f9ae of 16 November 2026, made with --enable-version3 and without --enable-gpl) | https://ffmpeg.org/ |
| LAME | The LAME project | LGPL-2.0-or-later | https://lame.sourceforge.io/ |
| Rubber Band Library | Particular Programs Ltd (Breakfast Quay) | GPL-2.0-or-later | https://breakfastquay.com/rubberband/ |
| Signalsmith Stretch and Signalsmith Linear | Geraint Luff, Signalsmith Audio Ltd | MIT | https://github.com/Signalsmith-Audio/signalsmith-stretch |
| libsndfile | Erik de Castro Lopo and the libsndfile team | LGPL-2.1-or-later | https://libsndfile.github.io/libsndfile/ |
| ONNX Runtime | Microsoft Corporation | MIT | https://onnxruntime.ai/ |
| Inter (typeface) | Rasmus Andersson and the Inter Project Authors | SIL Open Font License 1.1 | https://rsms.me/inter/ |
| Plus Jakarta Sans (typeface) | The Plus Jakarta Sans Project Authors (Tokotype) | SIL Open Font License 1.1 | https://github.com/tokotype/PlusJakartaSans |
| Montserrat (typeface) | The Montserrat Project Authors | SIL Open Font License 1.1 | https://github.com/JulietaUla/Montserrat |
| Questrial (typeface) | Joe Prince, Laura Meseguer and the Questrial Project Authors | SIL Open Font License 1.1 | https://github.com/googlefonts/questrial |

## Networks and research code

| Name | Authors | License | Page |
|---|---|---|---|
| vocal-remover (VR Architecture) | tsurumeso | MIT | https://github.com/tsurumeso/vocal-remover |
| KUIELab MDX-Net | KUIELab and Woosung Choi | MIT | https://github.com/kuielab/mdx-net |
| Demucs | Alexandre Defossez and Meta Platforms, Inc. | MIT | https://github.com/facebookresearch/demucs |
| Music Source Separation Training (MDX23C, Roformer, SCNet and Bandit training and reference code) | Roman Solovyev (ZFTurbo) | MIT | https://github.com/ZFTurbo/Music-Source-Separation-Training |
| BS-RoFormer and Mel-Band RoFormer | Phil Wang (lucidrains), after the papers by ByteDance | MIT | https://github.com/lucidrains/BS-RoFormer |
| SCNet | Weinan Tong (starrytong) and co-authors | see the project page | https://github.com/starrytong/SCNet |
| Bandit (cinematic audio source separation) | Karn N. Watcharasupat | Apache-2.0 | https://github.com/kwatcharasupat/bandit |
| Bandit v2 | Karn N. Watcharasupat, Chih-Wei Wu and Iroro Orife | Apache-2.0 | https://github.com/kwatcharasupat/bandit-v2 |
| Dynamic Band Splitting (DBS-BSRNN) | Kai Li (JusperLee) | Apache-2.0 | https://github.com/JusperLee/Dynamic-Band-Splitting |
| SubRoformer | ArchiMickey | MIT | https://github.com/ArchiMickey/SubRoformer |
| Music source separation (ViT Mel RoFormer reference) | Qiuqiang Kong | see the project page | https://github.com/qiuqiangkong/music_source_separation |
| Apollo (audio restoration) | Kai Li (JusperLee) | see the project page | https://github.com/JusperLee/Apollo |
| MedleyVox | Chang-Bin Jeon and co-authors | see the project page | https://github.com/jeonchangbin49/MedleyVox |
| AudioSR (versatile audio super resolution) | Haohe Liu and co-authors | see the project page | https://github.com/haoheliu/versatile_audio_super_resolution |
| UniverSR | Woongjib Choi and co-authors | MIT | https://github.com/woongzip1/UniverSR |
| Historical recordings denoiser (bwe_historical_recordings) | Eloi Moliner and Vesa Valimaki | see the project page | https://github.com/eloimoliner/bwe_historical_recordings |
| MuScriptor | Simon Rouard, Michael Krause, Axel Roebel, Carl-Johann Simon-Gabriel, Alexandre Defossez (Kyutai, Mirelo AI, IRCAM) | MIT (code). The model weights are CC BY-NC 4.0 with conditions of use and are not distributed with UVR | https://github.com/muscriptor/muscriptor |
| DeFormer | Or Tal, Yossi Adi (Meta) | UVR's own implementation, under UVR's MIT license. The model weights are CC BY-NC 4.0 with conditions of use and are not distributed with UVR | https://github.com/facebookresearch/DeFormer |
| Matchering | Sergree | GPL-3.0 | https://github.com/sergree/matchering |

## Libraries

| Name | Authors | License | Page |
|---|---|---|---|
| absl-py 2.5.0 | The Abseil Authors | Apache-2.0 | https://github.com/abseil/abseil-py |
| beartype 0.22.9 | Cecil Curry | MIT License | https://pypi.org/project/beartype/ |
| certifi 2026.7.22 | Kenneth Reitz | MPL-2.0 | https://github.com/certifi/python-certifi |
| cffi 2.1.1 | Armin Rigo, Maciej Fijalkowski | MIT-0 | https://github.com/python-cffi/cffi |
| charset-normalizer 3.5.2 | Ahmed R. TAHRI | MIT | https://charset-normalizer.readthedocs.io/ |
| cloudpickle 3.1.2 | The cloudpickle developer team | BSD-3-Clause | https://github.com/cloudpipe/cloudpickle |
| colorama 0.4.6 | Jonathan Hartley | BSD License | https://github.com/tartley/colorama |
| decorator 5.3.1 | Michele Simionato | BSD-2-Clause | https://pypi.org/project/decorator/ |
| einops 0.8.2 | Alex Rogozhnikov | MIT | https://github.com/arogozhnikov/einops |
| filelock 4.0.12 | Bernát Gábor | MIT | https://github.com/tox-dev/py-filelock |
| formulaic 1.2.2 | Matthew Wardrop | MIT | https://github.com/matthewwardrop/formulaic |
| fsspec 2026.9.0 | Martin Durant | BSD-3-Clause | https://github.com/fsspec/filesystem_spec |
| idna 3.20 | Kim Davies | BSD-3-Clause | https://github.com/kjd/idna |
| interface_meta 2.0.1 | Matthew Wardrop | MIT | https://github.com/matthewwardrop/interface_meta |
| Jinja2 3.1.6 | Pallets | BSD License | https://github.com/pallets/jinja/ |
| joblib 1.6.0 | Gael Varoquaux | BSD-3-Clause | https://joblib.readthedocs.io |
| julius 0.2.8 | Alexandre Défossez | MIT License | https://github.com/adefossez/julius |
| lazy-loader 0.6 | Scientific Python Developers | BSD-3-Clause | https://scientific-python.org/specs/spec-0001/ |
| librosa 1.0.0 | Brian McFee, librosa development team | ISC | https://librosa.org |
| llvmlite 0.50.0 | not stated | BSD-2-Clause AND Apache-2.0 WITH LLVM-exception | https://pypi.org/project/llvmlite/ |
| MarkupSafe 3.0.4 | Pallets | BSD-3-Clause | https://github.com/pallets/markupsafe/ |
| matchering 2.0.6 | Sergree | GPL-3.0 | https://github.com/sergree/matchering |
| ml_collections 1.1.0 | ML Collections Authors | Apache Software License | https://github.com/google/ml_collections |
| ml_dtypes 0.6.0 | ml_dtypes authors | Apache-2.0 | https://github.com/jax-ml/ml_dtypes |
| mpmath 1.3.0 | Fredrik Johansson | BSD | https://pypi.org/project/mpmath/ |
| msgpack 1.2.3 | Inada Naoki | Apache-2.0 | https://msgpack.org/ |
| narwhals 2.26.0 | Marco Gorelli | MIT | https://github.com/narwhals-dev/narwhals |
| natsort 8.4.0 | Seth M. Morton | MIT | https://github.com/SethMMorton/natsort |
| networkx 3.7 | Aric Hagberg | BSD-3-Clause | https://networkx.org/ |
| numba 0.68.0 | not stated | BSD | https://numba.pydata.org |
| numpy 2.5.3 | Travis E. Oliphant et al. | BSD-3-Clause and others (see its LICENSE) | https://numpy.org |
| onnx 1.23.2 | ONNX Contributors | Apache-2.0 | https://onnx.ai/ |
| onnx2pytorch 0.6.0 | Talmaj Marinc | apache-2.0 | https://github.com/ToriML/onnx2pytorch |
| onnxruntime-gpu 1.26.0 | Microsoft Corporation | MIT License | https://onnxruntime.ai |
| packaging 26.3 | Donald Stufft | Apache-2.0 OR BSD-2-Clause | https://github.com/pypa/packaging |
| pandas 3.0.6 | The Pandas Development Team | BSD 3-Clause License | https://pandas.pydata.org |
| patsy 1.0.3 | Nathaniel J. Smith | 2-clause BSD | https://github.com/pydata/patsy |
| pillow 12.3.0 | Jeffrey 'Alex' Clark | MIT-CMU | https://python-pillow.github.io |
| platformdirs 4.12.4 | Bernát Gábor, Julian Berman, Ofek Lev, Ronny Pfannschmidt | MIT | https://github.com/tox-dev/platformdirs |
| pooch 1.9.0 | The Pooch Developers | BSD-3-Clause | https://github.com/fatiando/pooch |
| protobuf 7.36.2 | not stated | 3-Clause BSD License | https://developers.google.com/protocol-buffers/ |
| pycparser 3.0 | Eli Bendersky | BSD-3-Clause | https://github.com/eliben/pycparser |
| PySide6 6.11.2 | Qt for Python Team | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | https://pyside.org |
| PySide6_Addons 6.11.2 | Qt for Python Team | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | https://pyside.org |
| PySide6_Essentials 6.11.2 | Qt for Python Team | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | https://pyside.org |
| python-dateutil 2.9.0.post0 | Gustavo Niemeyer | Apache-2.0 OR BSD-3-Clause | https://github.com/dateutil/dateutil |
| PyYAML 6.0.3 | Kirill Simonov | MIT | https://pyyaml.org/ |
| requests 2.34.2 | Kenneth Reitz | Apache-2.0 | https://github.com/psf/requests |
| resampy 0.4.3 | Brian McFee | ISC | https://github.com/bmcfee/resampy |
| rotary-embedding-torch 0.9.1 | Phil Wang | MIT | https://pypi.org/project/rotary-embedding-torch/ |
| samplerate 0.2.4 | Robin Scheibler, Tino Wagner | MIT | https://pypi.org/project/samplerate/ |
| scikit-learn 1.9.1 | scikit-learn developers | BSD-3-Clause | https://scikit-learn.org |
| scipy 1.18.1 | SciPy Developers | BSD-3-Clause | https://scipy.org/ |
| setuptools 81.0.0 | Python Packaging Authority | MIT | https://github.com/pypa/setuptools |
| shiboken6 6.11.2 | Qt for Python Team | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | https://pyside.org |
| six 1.17.0 | Benjamin Peterson | MIT | https://github.com/benjaminp/six |
| soundfile 0.14.0 | Bastian Bechtold | BSD 3-Clause License | https://github.com/bastibe/python-soundfile |
| soxr 1.1.0 | KEUM Myungchul | LGPL-2.1-or-later | https://github.com/dofuuz/python-soxr |
| spafe 0.3.3 | Ayoub Malek | BSD | https://github.com/SuperKogito/spafe |
| statsmodels 0.15.0 | statsmodels Developers | BSD-3-Clause | https://www.statsmodels.org |
| sympy 1.14.0 | SymPy development team | BSD | https://sympy.org |
| threadpoolctl 3.7.0 | Thomas Moreau | BSD-3-Clause | https://github.com/joblib/threadpoolctl |
| torch 2.11.0 | PyTorch Team | BSD-3-Clause | https://pytorch.org |
| torchaudio 2.11.0 | Soumith Chintala, David Pollack, Sean Naren, Peter Goldsborough, Moto Hira, Caroline Chen, Jeff Hwang, Zhaoheng Ni, Xiaohui Zhang | BSD License | https://github.com/pytorch/audio |
| torchvision 0.26.0 | PyTorch Core Team | BSD | https://github.com/pytorch/vision |
| tqdm 4.70.1 | tqdm developers | MPL-2.0 AND MIT | https://tqdm.github.io |
| typing_extensions 4.16.0 | Guido van Rossum, Jukka Lehtosalo, Łukasz Langa, Michael Lee | PSF-2.0 | https://github.com/python/typing_extensions |
| tzdata 2026.5 | Python Software Foundation | Apache-2.0 | https://github.com/python/tzdata |
| urllib3 2.8.0 | Andrey Petrov | MIT | https://urllib3.readthedocs.io |
| wrapt 2.5.0 | Graham Dumpleton | BSD-2-Clause | https://github.com/GrahamDumpleton/wrapt |

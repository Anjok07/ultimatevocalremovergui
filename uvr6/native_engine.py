"""Line-delimited JSON bridge for the SwiftUI client. No window or Qt event loop."""
import json
import signal
import sys

from uvr6 import cli
from uvr6.inference.progress import ProgressReporter
from uvr6.settings import schema


def send(**event):
    print(json.dumps(event), flush=True)


class Reporter(ProgressReporter):
    def on_console(self, text):
        send(message=text.strip())

    def on_progress(self, value):
        send(progress=value)


def option(key):
    value = schema.DEFAULT_DATA[key]
    limits = schema.NUMBER_RANGES.get(key)
    integer = type(value) is int
    special = None
    if key in schema.TEXT_NUMBER_RANGES:
        low, high, decimals, special = schema.TEXT_NUMBER_RANGES[key]
        limits = (low, high)
        integer = decimals == 0
    return dict(key=key, initial=str(value), toggle=isinstance(value, bool),
                choices=schema.CHOICES.get(key, ()), limits=limits, integer=integer, special=special)


def catalog(paths, registry):
    models = [dict(method=method, name=m.display_name, file=m.basename)
              for method, process in cli.METHODS.items() if process in cli.ARCH_OF_METHOD
              for m in registry.models(cli.ARCH_OF_METHOD[process])]
    groups = {
        "Processing": ("is_gpu_conversion", "performance_profile", "gpu_safe_mode", "model_sample_mode",
                       "model_sample_mode_duration", *schema.AUGMENT_KEYS),
        "Output": ("is_normalization", "normalize_target_db", "normalize_mode", "is_limiter",
                   "limiter_ceiling_db", "limiter_true_peak", "is_preserve_metadata", "is_add_model_name",
                   "is_create_model_folder", "wav_type_set", "flac_compression_level", "mp3_bit_set"),
        "mdx": ("mdx_segment_size", "is_chunk_mdxnet", "mdx_stems", "is_mdx23_combine_stems", *schema.MDX_KEYS[1:]),
        "demucs": schema.DEMUCS_KEYS[1:],
        "vr": schema.VR_KEYS[1:],
        "Stems": ("is_primary_stem_only", "is_secondary_stem_only", "is_set_vocal_splitter",
                  "set_vocal_splitter", "is_save_inst_set_vocal_splitter", "voc_split_save_opt",
                  "is_deverb_vocals", "deverb_vocal_opt"),
    }
    return dict(models=models, folder=str(paths.models_dir),
                groups={group: [option(k) for k in keys] for group, keys in groups.items()})


def main(argv):
    if argv in (["stream"], ["stream-pcm"]):
        from uvr6.live_stream import run
        paths, *_ = cli.make_environment(cli.build_parser().parse_args(["list-models"]))
        return run(paths.models_dir / "Demucs_Models" / "v3_v4_repo", pcm=argv == ["stream-pcm"])
    args = cli.build_parser().parse_args(argv)
    paths, registry, metadata, store = cli.make_environment(args)
    if args.command == "list-models":
        send(catalog=catalog(paths, registry))
        return 0
    if args.command != "separate":
        return 2
    reporter = Reporter()
    signal.signal(signal.SIGTERM, lambda *_: reporter.cancel_token.cancel())
    return cli.cmd_separate(args, paths, registry, metadata, store, reporter=reporter,
                            written=lambda files: send(files=list(map(str, files))))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

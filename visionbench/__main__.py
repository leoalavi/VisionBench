"""Command line: python -m visionbench {list,run,measure,report,classify,similarity,embed}"""

from __future__ import annotations

import argparse
import json

from .registry import DEFAULT_CLASSIFIER, REGIMES, list_specs


def _service(args):
    from .inference import VisionService
    return VisionService(None if args.device == "auto" else args.device,
                         commercial_only=not args.allow_noncommercial)


def _image(path: str):
    from PIL import Image
    return Image.open(path).convert("RGB")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m visionbench", description=__doc__)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    ap.add_argument("--allow-noncommercial", action="store_true",
                    help="permit weights whose licence forbids commercial use")
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="registered models, regimes and licences")
    p = sub.add_parser("run", help="run experiments from TOML configs")
    p.add_argument("configs", nargs="+")
    p = sub.add_parser("measure", help="latency, size and memory, one process per model")
    p.add_argument("--devices", nargs="+", choices=("cpu", "mps", "cuda"),
                   help="default: every device available on this machine")
    p.add_argument("--trials", type=int, default=60)
    sub.add_parser("report", help="print tables built from results/visionbench")
    p = sub.add_parser("classify", help="classify an image")
    p.add_argument("image")
    p.add_argument("--model", default=DEFAULT_CLASSIFIER)
    p.add_argument("--regime", default="linear_probe", choices=REGIMES)
    p.add_argument("--labels", nargs="+", help="custom labels (SigLIP 2 zero-shot, unevaluated)")
    p = sub.add_parser("similarity", help="score texts against an image")
    p.add_argument("image")
    p.add_argument("texts", nargs="+")
    p = sub.add_parser("embed", help="print an image embedding as JSON")
    p.add_argument("image")
    p.add_argument("--model", default=DEFAULT_CLASSIFIER)
    args = ap.parse_args(argv)

    if args.command == "list":
        for s in list_specs():
            use = "commercial OK" if s.license.commercial_use else "NON-COMMERCIAL"
            print(f"{s.key:16s} {s.license.name:28s} {use:15s} {', '.join(s.regimes)}")
    elif args.command == "run":
        import torch

        from model_utils import select_device

        from .runner import run
        device = select_device() if args.device == "auto" else torch.device(args.device)
        for config in args.configs:
            run(config, device)
    elif args.command == "measure":
        from .measure import available_devices, measure_isolated
        from .report import EFFICIENCY_FILE
        from .runner import RESULTS_DIR, environment, write_json
        devices = args.devices or available_devices()
        rows = []
        for spec in list_specs():
            for regime in (r for r in ("linear_probe", "zero_shot") if r in spec.regimes):
                for device in devices:
                    rows.append(measure_isolated(spec.key, regime, device, args.trials))
                    print(json.dumps(rows[-1]), flush=True)
        write_json(RESULTS_DIR / EFFICIENCY_FILE,
                   {"environment": environment("+".join(devices)), "measurements": rows})
    elif args.command == "report":
        from .report import build_summary
        print(build_summary())
    else:
        from PIL import Image

        from .inference import LicenseError

        try:
            image = _image(args.image)
        except (OSError, Image.DecompressionBombError) as exc:
            raise SystemExit(f"Cannot read {args.image}: {exc}") from exc
        service = _service(args)
        try:
            if args.command == "classify" and args.labels:
                result = service.classify_zero_shot(image, args.labels)
            elif args.command == "classify":
                result = service.classify(image, args.model, args.regime)
            elif args.command == "similarity":
                result = service.similarity(image, args.texts)
            else:
                result = service.embed(image, args.model)
        except LicenseError as exc:
            raise SystemExit(f"{exc}\nTo opt in here, put --allow-noncommercial before the command.") from exc
        except (KeyError, ValueError) as exc:   # unknown model or unsupported method
            raise SystemExit(exc.args[0]) from exc
        print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()

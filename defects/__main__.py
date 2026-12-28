"""Command line: python -m defects {size,fetch,train,evaluate,export,benchmark,serve}."""

import argparse
import json
from pathlib import Path

from defects.fetch import CATEGORIES, fetch, locate
from defects.metrics import cost_per_thousand
from defects.patchcore import Config
from defects.pipeline import evaluate, train


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="defects", description=__doc__)
    parser.add_argument("command", choices=["size", "fetch", "train", "evaluate", "export", "benchmark", "serve"])
    parser.add_argument("category", choices=CATEGORIES)
    parser.add_argument("--data", type=Path, default=Path("data/visa"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--file", default="model.onnx", help="model file to serve")
    parser.add_argument("--engine", choices=["onnxruntime", "openvino"], default="onnxruntime")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--backbone", default=Config.backbone)
    parser.add_argument("--image-size", type=int, default=Config.image_size)
    parser.add_argument("--crop", action="store_true", help="cut a fixed window around the product")
    parser.add_argument("--bank-size", type=int, default=Config.bank_size)
    parser.add_argument("--false-reject-rate", type=float, default=0.02)
    parser.add_argument("--defect-rate", type=float, default=0.01, help="share of defective parts on the real line")
    parser.add_argument("--escape-cost", type=float, default=100.0)
    parser.add_argument("--false-reject-cost", type=float, default=2.0)
    options = parser.parse_args(arguments)
    name = f"{options.category}-{options.image_size}{'-crop' if options.crop else ''}"
    model, reports = options.models / name, options.reports / name

    if options.command == "size":
        start, end = locate(options.category)
        print(f"{options.category}: {(end - start) / 1e6:.0f} MB")
    elif options.command == "fetch":
        print(f"{fetch(options.category, options.data)} files in {options.data / options.category}")
    elif options.command == "train":
        config = Config(backbone=options.backbone, image_size=options.image_size, bank_size=options.bank_size)
        print(
            json.dumps(
                train(options.data, options.category, model, config, options.false_reject_rate, options.crop), indent=2
            )
        )
    elif options.command == "export":
        from defects.export import export

        print(json.dumps(export(options.data, model), indent=2))
    elif options.command == "benchmark":
        from defects.benchmark import benchmark

        print(json.dumps(benchmark(options.data, model, reports), indent=2))
    elif options.command == "serve":
        import uvicorn

        from defects.runtime import Inspector
        from defects.server import create_app

        uvicorn.run(create_app(Inspector(model, options.file, options.engine)), host="127.0.0.1", port=options.port)
    else:
        report = evaluate(options.data, model, reports)
        print(json.dumps(report, indent=2))
        cost = cost_per_thousand(
            report["decisions"], options.defect_rate, options.escape_cost, options.false_reject_cost
        )
        print(f"expected cost per 1000 parts: {cost:.2f}")


if __name__ == "__main__":
    main()

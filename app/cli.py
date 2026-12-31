"""Command-line counterpart to the local browser interface."""
import argparse
import sys
import uuid
from pathlib import Path
from config import ROOT, STATE, setup, write_json

def main():
    parser = argparse.ArgumentParser(description="WasteVision offline command line")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--imgsz", type=int, default=416)
    train.add_argument("--batch", type=int, default=4)
    train.add_argument("--lr0", type=float, default=0.001)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--split", choices=["val", "test"], default="test")
    prepare = commands.add_parser("prepare", help="Explicitly download TACO data; requires internet")
    prepare.add_argument("--limit", type=int, default=240)
    prepare.add_argument("--seed", type=int, default=42)
    imp = commands.add_parser("import")
    imp.add_argument("archive", type=str)
    predict = commands.add_parser("detect")
    predict.add_argument("image", type=str)
    predict.add_argument("--confidence", type=float, default=0.25)
    predict.add_argument("--output", type=str, default="reports/prediction.json")
    args = parser.parse_args()
    setup()
    from jobs import Jobs
    # CLI jobs must not run simultaneously with the web app or another CLI job.
    if args.command == "detect":
        from engine import Detector
        result = Detector().detect(Path(args.image).read_bytes(), args.confidence)
        import base64
        target = Path(args.output).resolve()
        if not target.is_relative_to(ROOT):
            parser.error("Output must be inside the portable application folder.")
        target.parent.mkdir(parents=True, exist_ok=True)
        image = result.pop("image")
        target.with_suffix(".jpg").write_bytes(base64.b64decode(image.split(",", 1)[1]))
        write_json(target, result)
        print(target)
        return 0
    params = vars(args).copy()
    kind = params.pop("command")
    if kind == "import":
        # Worker owns its temporary archive and removes it after validation.
        import shutil
        archive = Path(params["archive"]).resolve()
        temporary = STATE / "tmp" / (uuid.uuid4().hex + ".zip")
        shutil.copy2(archive, temporary)
        params["archive"] = str(temporary)
    from server import integer, number
    if kind == "train":
        params["epochs"] = integer(params["epochs"], 1, 500, "Epochs")
        params["imgsz"] = integer(params["imgsz"], 128, 1024, "Image size")
        params["batch"] = integer(params["batch"], 1, 32, "Batch size")
        params["lr0"] = number(params["lr0"], 0.000001, 0.1, "Learning rate")
        if params["imgsz"] % 32:
            parser.error("Image size must be a multiple of 32.")
    identity = "cli-" + uuid.uuid4().hex[:12]
    folder = STATE / "jobs" / identity
    folder.mkdir(parents=True)
    spec = {"id": identity, "kind": kind, "arguments": params, "folder": str(folder)}
    write_json(folder / "spec.json", spec)
    from worker import main as run
    return run(folder / "spec.json")

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    raise SystemExit(main())

from totalsegmentator.python_api import totalsegmentator
from glob import glob
from pathlib import Path
import argparse
import os

MERLIN_DATASET = Path("/path/to/merlin/dataset")
IMAGE_DIR  = MERLIN_DATASET / "merlin_data"
OUTPUT_DIR = MERLIN_DATASET / "totalsegmentator_segmentations"

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank",       type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--gpu",        type=int, default=0)
    parser.add_argument("--case_list",  type=str, default=None)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_dir = Path("ts_logs")
    log_dir.mkdir(exist_ok=True)
    log_file = open(log_dir / f"rank{args.rank}.log", "a")

    def log(msg):
        print(msg)
        log_file.write(msg + "\n")
        log_file.flush()

    failed_log = log_dir / f"failed_rank{args.rank}.txt"

    if args.case_list:
        with open(args.case_list) as f:
            case_ids = [line.strip() for line in f if line.strip()]
        all_image_paths = [str(IMAGE_DIR / (cid + ".nii.gz")) for cid in case_ids]
    else:
        all_image_paths = sorted(glob(str(IMAGE_DIR / "*.nii.gz")))

    image_paths = all_image_paths[args.rank::args.world_size]
    log(f"Rank {args.rank}/{args.world_size} | GPU {args.gpu} | {len(image_paths)} images assigned")

    for i, image_path in enumerate(image_paths):
        case_id     = os.path.basename(image_path).replace(".nii.gz", "")
        output_path = str(OUTPUT_DIR / case_id)

        if os.path.isfile(output_path + ".nii") or os.path.isfile(output_path + ".nii.gz"):
            log(f"[{i+1}/{len(image_paths)}] Skipping {case_id} (already done)")
            continue

        log(f"[{i+1}/{len(image_paths)}] Segmenting {case_id} ...")
        try:
            totalsegmentator(image_path, output_path, device=f"gpu:{args.gpu}", ml=True)
            log(f"[{i+1}/{len(image_paths)}] Done: {case_id}")
        except Exception as e:
            log(f"[{i+1}/{len(image_paths)}] FAILED: {case_id} — {e}")
            with open(failed_log, "a") as f:
                f.write(f"{image_path}\t{e}\n")

    log_file.close()

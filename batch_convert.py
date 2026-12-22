import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from converter import convert_epub_or_cbz
from engine import MangaT2SEngine

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = str(BASE_DIR / "models" / "detector-v4-s_int8.onnx")

_WORKER_ENGINE = None


def _init_worker(opencc_config: str, font_weight: str):
    global _WORKER_ENGINE
    _WORKER_ENGINE = MangaT2SEngine(
        MODEL_PATH, opencc_config=opencc_config, font_weight=font_weight
    )


def _process_one(job):
    src_path, out_dir, preview_dir, opencc_config, font_weight = job
    src = Path(src_path)
    t0 = time.time()
    try:
        res = convert_epub_or_cbz(
            input_path=str(src),
            output_dir=str(out_dir),
            preview_dir=str(preview_dir),
            engine=_WORKER_ENGINE,
            export_format="kfx",
            skip_cover=True,
            display_filename=src.name,
            save_previews=False,
        )
        dt = time.time() - t0
        return (
            True,
            src.name,
            res["total_pages"],
            res["changed_bubbles"],
            res["kfx_path"],
            round(dt, 1),
            None,
        )
    except Exception as e:
        dt = time.time() - t0
        return (False, src.name, 0, 0, None, round(dt, 1), str(e))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path.home() / "Downloads" / "Manga"))
    parser.add_argument(
        "--series",
        nargs="+",
        default=[],
        help="Series folder names under --root",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="0 means all")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output KFX files")
    parser.add_argument("--opencc", default="hk2s")
    parser.add_argument("--font", default="medium")
    args = parser.parse_args()

    root = Path(args.root)
    # Build quick OpenCC converter just to check expected output filename for resume/skip
    from opencc import OpenCC
    cc = OpenCC(args.opencc)

    jobs = []
    skipped = 0
    for s in args.series:
        in_kfx = root / s / "繁体字版_KFX"
        in_epub = root / s / "繁体字版_EPUB"
        out_dir = root / s / "简体中文版_KFX"
        src_files = []
        if in_kfx.exists() and any(in_kfx.glob("*.kfx")):
            src_files = sorted(in_kfx.glob("*.kfx"))
        elif in_epub.exists() and any(in_epub.glob("*.epub")):
            src_files = sorted(in_epub.glob("*.epub"))
        if not src_files:
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in src_files:
            simp_stem = cc.convert(f.stem).replace("妳", "你").replace("甚么", "什么")
            if not simp_stem.endswith("_简体"):
                simp_stem = f"{simp_stem}_简体"
            expected = out_dir / f"{simp_stem}.kfx"
            if (not args.force) and expected.exists() and expected.stat().st_size > 100_000:
                skipped += 1
                continue
            prev_dir = BASE_DIR / "workspace" / "batch_previews" / s / f.stem
            jobs.append((str(f), str(out_dir), str(prev_dir), args.opencc, args.font))

    if args.limit > 0:
        jobs = jobs[: args.limit]

    print(
        f"[Batch] Found {len(jobs)} books to convert (skipped {skipped} already done). Workers={args.workers}",
        flush=True,
    )
    if not jobs:
        print("[Batch] Nothing to do!", flush=True)
        return

    ok_cnt = 0
    err_cnt = 0
    t_all = time.time()

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(args.opencc, args.font),
    ) as ex:
        futs = [ex.submit(_process_one, j) for j in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            ok, name, pages, bubbles, out_p, dt, err = fut.result()
            if ok:
                ok_cnt += 1
                print(
                    f"[{idx}/{len(jobs)}] OK   {name} | {pages}p | {bubbles} bubbles | {dt}s -> {os.path.basename(out_p)}",
                    flush=True,
                )
            else:
                err_cnt += 1
                print(
                    f"[{idx}/{len(jobs)}] FAIL {name} | {dt}s | {err}",
                    flush=True,
                )

    print(
        f"[Batch] Finished! ok={ok_cnt}, fail={err_cnt}, total_time={round(time.time()-t_all, 1)}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

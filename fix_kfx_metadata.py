import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

EBOOK_CONVERT = "/Applications/calibre.app/Contents/MacOS/ebook-convert"
EBOOK_META = "/Applications/calibre.app/Contents/MacOS/ebook-meta"

SERIES_AUTHORS = {
    "噬谎者": "迫稔雄",
    "一拳超人": "村田雄介 & ONE",
    "咒术回战": "芥见下々",
    "大剑": "八木教广",
}


def parse_title_author(series: str, stem: str):
    # Clean trailing _简体
    s = re.sub(r"_简体$", "", stem).strip()
    # Common pattern: "书名 - 卷XX - 作者"
    parts = [p.strip() for p in s.split(" - ")]
    author = SERIES_AUTHORS.get(series, "Unknown")
    if len(parts) >= 3:
        title = f"{series} - {parts[1]}"
        if parts[2]:
            author = parts[2].replace(",", " & ")
    elif len(parts) == 2:
        title = f"{series} - {parts[1]}"
    else:
        title = s
    return title, author


def fix_one(args):
    series, path_str = args
    p = Path(path_str)
    t0 = time.time()
    try:
        # Check current title first; skip if already fixed (not Unknown)
        meta_out = subprocess.run([EBOOK_META, str(p)], capture_output=True, text=True).stdout
        m = re.search(r"^Title\s*:\s*(.+)$", meta_out, re.MULTILINE)
        if m and m.group(1).strip().lower() != "unknown":
            return ("skip", p.name, m.group(1).strip(), round(time.time() - t0, 1))

        title, author = parse_title_author(series, p.stem)
        tmp = p.with_suffix(".tmp_meta.kfx")
        proc = subprocess.run(
            [EBOOK_CONVERT, str(p), str(tmp), "--title", title, "--authors", author],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not tmp.exists() or tmp.stat().st_size < 100_000:
            if tmp.exists():
                tmp.unlink()
            return ("fail", p.name, (proc.stderr or proc.stdout)[-200:], round(time.time() - t0, 1))

        os.replace(tmp, p)
        return ("ok", p.name, f"{title} / {author}", round(time.time() - t0, 1))
    except Exception as e:
        return ("fail", p.name, str(e), round(time.time() - t0, 1))


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Fix KFX book title/author metadata to Simplified Chinese")
    parser.add_argument("--root", default=str(Path.home() / "Downloads" / "Manga_Simplified_KFX"))
    parser.add_argument("--series", nargs="*", default=[])
    args = parser.parse_args()

    root = Path(args.root)
    jobs = []
    if args.series:
        for series in args.series:
            d = root / series / "简体中文版_KFX"
            if not d.exists():
                continue
            for f in sorted(d.glob("*.kfx")):
                if f.name.endswith(".tmp_meta.kfx"):
                    continue
                jobs.append((series, str(f)))
    else:
        for f in sorted(root.glob("*.kfx")):
            if f.name.endswith(".tmp_meta.kfx"):
                continue
            jobs.append((root.name, str(f)))

    print(f"[MetaFix] Total {len(jobs)} KFX files to check/fix with 6 workers...", flush=True)
    ok = skip = fail = 0
    t_all = time.time()
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(fix_one, j) for j in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            st, name, info, dt = fut.result()
            if st == "ok":
                ok += 1
            elif st == "skip":
                skip += 1
            else:
                fail += 1
            if idx % 10 == 0 or idx == len(jobs) or st == "fail":
                print(f"[{idx}/{len(jobs)}] {st.upper():4s} {name} -> {info} ({dt}s)", flush=True)
    print(f"[MetaFix] Done! ok={ok}, skip={skip}, fail={fail}, total={round(time.time()-t_all, 1)}s", flush=True)


if __name__ == "__main__":
    main()

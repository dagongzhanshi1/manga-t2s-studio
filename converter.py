from contextlib import contextmanager
import io
import os
import re
import shutil
import subprocess
import tempfile
import threading
import zipfile
from pathlib import Path
from typing import Callable, Dict, List, Optional

try:
    import fcntl
except ImportError:
    fcntl = None

from PIL import Image

from engine import MangaT2SEngine

_CALIBRE_THREAD_LOCK = threading.Lock()


def _find_calibre_tool(tool_name: str) -> Optional[str]:
    found = shutil.which(tool_name)
    if found:
        return found
    candidates = [
        f"/Applications/calibre.app/Contents/MacOS/{tool_name}",
        rf"C:\Program Files\Calibre2\{tool_name}.exe",
        rf"C:\Program Files (x86)\Calibre2\{tool_name}.exe",
        f"/usr/bin/{tool_name}",
        f"/usr/local/bin/{tool_name}",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


@contextmanager
def _calibre_lock():
    with _CALIBRE_THREAD_LOCK:
        if fcntl is not None:
            lock_path = Path(tempfile.gettempdir()) / "calibre_kfx_io.lock"
            with open(lock_path, "w") as lock_f:
                fcntl.flock(lock_f, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_f, fcntl.LOCK_UN)
        else:
            yield


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
SKIP_NAME_PATTERNS = ("cover", "createby", "theend", "logo", "credit")


def is_kfx_available() -> bool:
    return _find_calibre_tool("ebook-convert") is not None


def should_skip_image(filename: str, skip_cover: bool = True) -> bool:
    if not skip_cover:
        return False
    low = os.path.basename(filename).lower()
    return any(p in low for p in SKIP_NAME_PATTERNS)


def convert_epub_or_cbz(
    input_path: str,
    output_dir: str,
    preview_dir: str,
    engine: MangaT2SEngine,
    export_format: str = "kfx",  # "kfx", "epub", "both"
    skip_cover: bool = True,
    progress_cb: Optional[Callable[[Dict], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    display_filename: Optional[str] = None,
    save_previews: bool = True,
) -> Dict:
    """
    Convert a single manga .epub / .cbz / .zip from Traditional Chinese white bubbles
    to Simplified Chinese, preserving kmoe EPUB structure & metadata (converting title to SC),
    and optionally exporting Amazon Kindle KFX via Calibre + kfxgen.
    """
    in_path = Path(input_path)
    out_dir = Path(output_dir)
    prev_dir = Path(preview_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if save_previews:
        prev_dir.mkdir(parents=True, exist_ok=True)

    # Convert output filename to Simplified Chinese too
    base_stem = Path(display_filename).stem if display_filename else in_path.stem
    simp_stem = engine.convert_text(base_stem)
    if not simp_stem.endswith("_简体"):
        simp_stem = f"{simp_stem}_简体"

    # If input is .mobi / .azw3 / .azw / .kfx / .kfx-zip, convert to intermediate .epub via Calibre first
    temp_converted_epub: Optional[Path] = None
    ext_lower = in_path.suffix.lower()
    if ext_lower in (".mobi", ".azw3", ".azw", ".kfx", ".kfx-zip"):
        ebook_convert = _find_calibre_tool("ebook-convert")
        if not ebook_convert:
            raise RuntimeError("处理 .kfx/.mobi/.azw3 需要 Calibre ebook-convert")
        if progress_cb:
            progress_cb(
                {
                    "stage": "converting",
                    "total_pages": 0,
                    "processed_pages": 0,
                    "total_bubbles": 0,
                    "changed_bubbles": 0,
                    "previews": [],
                }
            )
        tmp_dir = Path(tempfile.mkdtemp(prefix="manga_unpack_"))
        temp_converted_epub = tmp_dir / f"{in_path.stem}.epub"
        with _calibre_lock():
            proc = subprocess.run(
                [ebook_convert, str(in_path), str(temp_converted_epub)],
                capture_output=True,
                text=True,
            )
        if proc.returncode != 0 or not temp_converted_epub.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
            err_tail = (proc.stderr or proc.stdout or "")[-500:]
            raise RuntimeError(f"KFX/MOBI 解包失败: {err_tail}")
        in_path = temp_converted_epub

    is_epub = in_path.suffix.lower() == ".epub"
    temp_epub_path = out_dir / f"{simp_stem}.epub"
    final_kfx_path = out_dir / f"{simp_stem}.kfx"

    total_pages = 0
    processed_pages = 0
    total_bubbles = 0
    changed_bubbles = 0
    previews: List[Dict] = []

    with zipfile.ZipFile(in_path, "r") as zin:
        all_entries = zin.infolist()
        img_entries = [
            info
            for info in all_entries
            if not info.is_dir() and info.filename.lower().endswith(IMAGE_EXTS)
        ]
        total_pages = len(img_entries)

        if progress_cb:
            progress_cb(
                {
                    "stage": "converting",
                    "total_pages": total_pages,
                    "processed_pages": 0,
                    "total_bubbles": 0,
                    "changed_bubbles": 0,
                    "previews": [],
                }
            )

        # Write converted EPUB (or CBZ if input was cbz/zip)
        out_archive_path = temp_epub_path if is_epub else (out_dir / f"{simp_stem}.cbz")
        with zipfile.ZipFile(out_archive_path, "w") as zout:
            # EPUB spec requires 'mimetype' first and uncompressed
            if is_epub:
                for info in all_entries:
                    if info.filename == "mimetype":
                        zout.writestr(info, zin.read(info.filename), compress_type=zipfile.ZIP_STORED)
                        break

            for info in all_entries:
                if cancel_check and cancel_check():
                    raise RuntimeError("用户已取消任务")

                if is_epub and info.filename == "mimetype":
                    continue

                raw_bytes = zin.read(info.filename)

                # Convert OPF / NCX / HTML titles & metadata to Simplified Chinese
                if info.filename.lower().endswith((".opf", ".ncx", ".xhtml", ".html")):
                    try:
                        txt = raw_bytes.decode("utf-8")
                        txt = engine.convert_text(txt)
                        txt = txt.replace(">zh-HK<", ">zh-CN<").replace(">zh-TW<", ">zh-CN<")
                        zout.writestr(info, txt.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
                        continue
                    except Exception:
                        pass

                # Process manga page images
                if not info.is_dir() and info.filename.lower().endswith(IMAGE_EXTS):
                    processed_pages += 1
                    ext = os.path.splitext(info.filename)[1].lower()

                    if should_skip_image(info.filename, skip_cover=skip_cover):
                        zout.writestr(info, raw_bytes, compress_type=zipfile.ZIP_DEFLATED)
                    else:
                        try:
                            orig_img = Image.open(io.BytesIO(raw_bytes))
                            res = engine.process_page(orig_img)
                            total_bubbles += res.total_bubbles
                            changed_bubbles += res.changed_bubbles

                            if res.changed_bubbles > 0:
                                # Save back with high quality
                                buf = io.BytesIO()
                                if ext in (".jpg", ".jpeg"):
                                    res.image.save(buf, format="JPEG", quality=92, optimize=True)
                                elif ext == ".png":
                                    res.image.save(buf, format="PNG", optimize=True)
                                else:
                                    res.image.save(buf, format="WEBP", quality=92)
                                zout.writestr(info, buf.getvalue(), compress_type=zipfile.ZIP_DEFLATED)

                                # Save up to 8 preview before/after pairs for dashboard inspection
                                if save_previews and len(previews) < 8 and (
                                    len(previews) < 3 or processed_pages % max(1, total_pages // 8) == 0
                                ):
                                    p_idx = len(previews) + 1
                                    orig_name = f"p{p_idx}_orig.jpg"
                                    simp_name = f"p{p_idx}_simp.jpg"
                                    orig_img.convert("RGB").save(prev_dir / orig_name, format="JPEG", quality=85)
                                    res.image.save(prev_dir / simp_name, format="JPEG", quality=85)
                                    previews.append(
                                        {
                                            "page": processed_pages,
                                            "filename": os.path.basename(info.filename),
                                            "changed_bubbles": res.changed_bubbles,
                                            "orig_file": orig_name,
                                            "simp_file": simp_name,
                                        }
                                    )
                            else:
                                # No Traditional chars found on this page -> keep original bytes lossless!
                                zout.writestr(info, raw_bytes, compress_type=zipfile.ZIP_DEFLATED)
                        except Exception:
                            zout.writestr(info, raw_bytes, compress_type=zipfile.ZIP_DEFLATED)

                    if progress_cb:
                        progress_cb(
                            {
                                "stage": "converting",
                                "total_pages": total_pages,
                                "processed_pages": processed_pages,
                                "total_bubbles": total_bubbles,
                                "changed_bubbles": changed_bubbles,
                                "previews": previews,
                            }
                        )
                else:
                    zout.writestr(info, raw_bytes, compress_type=zipfile.ZIP_DEFLATED)

    # Export to Amazon KFX if requested
    kfx_output = None
    epub_output = str(out_archive_path)

    if export_format in ("kfx", "both"):
        if not is_kfx_available():
            raise RuntimeError("未找到 Calibre ebook-convert，无法导出 KFX")

        if progress_cb:
            progress_cb(
                {
                    "stage": "exporting_kfx",
                    "total_pages": total_pages,
                    "processed_pages": total_pages,
                    "total_bubbles": total_bubbles,
                    "changed_bubbles": changed_bubbles,
                    "previews": previews,
                }
            )

        # Ensure valid Title/Author metadata if source KFX had "Unknown"
        ebook_convert = _find_calibre_tool("ebook-convert")
        ebook_meta = _find_calibre_tool("ebook-meta")
        cmd = [ebook_convert, str(out_archive_path), str(final_kfx_path)]
        meta_check = ""
        if ebook_meta:
            meta_check = subprocess.run(
                [ebook_meta, str(out_archive_path)],
                capture_output=True,
                text=True,
            ).stdout
        m_title = re.search(r"^Title\s*:\s*(.+)$", meta_check, re.MULTILINE)
        if not m_title or m_title.group(1).strip().lower() == "unknown":
            clean_title = re.sub(r"_简体$", "", simp_stem).strip()
            parts = [p.strip() for p in clean_title.split(" - ")]
            if len(parts) >= 3:
                cmd += ["--title", f"{parts[0]} - {parts[1]}", "--authors", parts[2].replace(",", " & ")]
            else:
                cmd += ["--title", clean_title]
        with _calibre_lock():
            proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not final_kfx_path.exists():
            err_tail = (proc.stderr or proc.stdout or "")[-600:]
            raise RuntimeError(f"KFX 导出失败: {err_tail}")
        kfx_output = str(final_kfx_path)

        # If user only wants KFX, remove intermediate epub to keep output folder clean
        if export_format == "kfx" and out_archive_path.exists():
            out_archive_path.unlink()
            epub_output = None

    if temp_converted_epub is not None:
        shutil.rmtree(temp_converted_epub.parent, ignore_errors=True)

    return {
        "total_pages": total_pages,
        "processed_pages": processed_pages,
        "total_bubbles": total_bubbles,
        "changed_bubbles": changed_bubbles,
        "kfx_path": kfx_output,
        "epub_path": epub_output,
        "previews": previews,
    }

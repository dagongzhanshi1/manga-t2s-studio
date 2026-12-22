import os
import queue
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from converter import convert_epub_or_cbz, is_kfx_available
from engine import MangaT2SEngine

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "detector-v4-s_int8.onnx"
WORK_DIR = BASE_DIR / "workspace"
UPLOAD_DIR = WORK_DIR / "uploads"
PREVIEW_ROOT = WORK_DIR / "previews"
OUTPUT_DIR = Path.home() / "Downloads" / "Manga_Simplified_KFX"

for d in (UPLOAD_DIR, PREVIEW_ROOT, OUTPUT_DIR):
    d.mkdir(parents=True, exist_ok=True)


@dataclass
class TaskItem:
    id: str
    filename: str
    input_path: str
    status: str = "queued"  # queued, converting, exporting_kfx, done, error, cancelled
    stage: str = "queued"
    total_pages: int = 0
    processed_pages: int = 0
    total_bubbles: int = 0
    changed_bubbles: int = 0
    export_format: str = "kfx"
    opencc_config: str = "hk2s"
    font_weight: str = "medium"
    skip_cover: bool = True
    kfx_path: Optional[str] = None
    epub_path: Optional[str] = None
    error: Optional[str] = None
    previews: List[Dict] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    cancelled: bool = False

    def to_public_dict(self) -> Dict:
        d = asdict(self)
        d.pop("input_path", None)
        d["kfx_name"] = os.path.basename(self.kfx_path) if self.kfx_path else None
        d["epub_name"] = os.path.basename(self.epub_path) if self.epub_path else None
        elapsed = None
        if self.started_at:
            end_t = self.finished_at or time.time()
            elapsed = round(end_t - self.started_at, 1)
        d["elapsed_sec"] = elapsed
        return d


class TaskManager:
    def __init__(self):
        self.tasks: Dict[str, TaskItem] = {}
        self.task_order: List[str] = []
        self.q: "queue.Queue[str]" = queue.Queue()
        self.lock = threading.Lock()
        self._engine: Optional[MangaT2SEngine] = None
        self._worker = threading.Thread(target=self._run_loop, daemon=True)
        self._worker.start()

    def _get_engine(self) -> MangaT2SEngine:
        if self._engine is None:
            self._engine = MangaT2SEngine(str(MODEL_PATH))
        return self._engine

    def add_task(
        self,
        filename: str,
        input_path: str,
        export_format: str,
        opencc_config: str,
        font_weight: str,
        skip_cover: bool,
    ) -> TaskItem:
        tid = uuid.uuid4().hex[:10]
        item = TaskItem(
            id=tid,
            filename=filename,
            input_path=input_path,
            export_format=export_format,
            opencc_config=opencc_config,
            font_weight=font_weight,
            skip_cover=skip_cover,
        )
        with self.lock:
            self.tasks[tid] = item
            self.task_order.insert(0, tid)
        self.q.put(tid)
        return item

    def cancel_task(self, tid: str) -> bool:
        with self.lock:
            item = self.tasks.get(tid)
            if not item:
                return False
            if item.status in ("queued", "converting", "exporting_kfx"):
                item.cancelled = True
                if item.status == "queued":
                    item.status = "cancelled"
                    item.stage = "cancelled"
                return True
        return False

    def retry_task(self, tid: str) -> bool:
        with self.lock:
            item = self.tasks.get(tid)
            if not item or not os.path.exists(item.input_path):
                return False
            item.status = "queued"
            item.stage = "queued"
            item.error = None
            item.cancelled = False
            item.processed_pages = 0
            item.total_bubbles = 0
            item.changed_bubbles = 0
            item.started_at = None
            item.finished_at = None
            item.previews = []
        self.q.put(tid)
        return True

    def delete_task(self, tid: str) -> bool:
        with self.lock:
            item = self.tasks.get(tid)
            if not item:
                return False
            if item.status in ("converting", "exporting_kfx"):
                item.cancelled = True
            self.tasks.pop(tid, None)
            if tid in self.task_order:
                self.task_order.remove(tid)
        prev_dir = PREVIEW_ROOT / tid
        if prev_dir.exists():
            shutil.rmtree(prev_dir, ignore_errors=True)
        return True

    def clear_finished(self):
        with self.lock:
            to_del = [
                tid
                for tid, item in self.tasks.items()
                if item.status in ("done", "error", "cancelled")
            ]
        for tid in to_del:
            self.delete_task(tid)

    def snapshot(self) -> Dict:
        with self.lock:
            items = [self.tasks[tid].to_public_dict() for tid in self.task_order if tid in self.tasks]
        total = len(items)
        done = sum(1 for i in items if i["status"] == "done")
        running = sum(1 for i in items if i["status"] in ("converting", "exporting_kfx"))
        queued = sum(1 for i in items if i["status"] == "queued")
        total_changed_bubbles = sum(i["changed_bubbles"] for i in items)
        return {
            "kfx_available": is_kfx_available(),
            "output_dir": str(OUTPUT_DIR),
            "stats": {
                "total": total,
                "done": done,
                "running": running,
                "queued": queued,
                "changed_bubbles": total_changed_bubbles,
            },
            "tasks": items,
        }

    def _run_loop(self):
        while True:
            tid = self.q.get()
            with self.lock:
                item = self.tasks.get(tid)
                if not item or item.cancelled:
                    self.q.task_done()
                    continue
                item.status = "converting"
                item.stage = "converting"
                item.started_at = time.time()

            try:
                engine = self._get_engine()
                engine.set_options(
                    opencc_config=item.opencc_config,
                    font_weight=item.font_weight,
                )

                def on_progress(info: Dict):
                    with self.lock:
                        if tid in self.tasks:
                            t = self.tasks[tid]
                            t.stage = info.get("stage", t.stage)
                            if t.stage == "exporting_kfx":
                                t.status = "exporting_kfx"
                            t.total_pages = info.get("total_pages", t.total_pages)
                            t.processed_pages = info.get("processed_pages", t.processed_pages)
                            t.total_bubbles = info.get("total_bubbles", t.total_bubbles)
                            t.changed_bubbles = info.get("changed_bubbles", t.changed_bubbles)
                            if "previews" in info:
                                t.previews = list(info["previews"])

                def is_cancelled() -> bool:
                    with self.lock:
                        t = self.tasks.get(tid)
                        return (t is None) or t.cancelled

                res = convert_epub_or_cbz(
                    input_path=item.input_path,
                    output_dir=str(OUTPUT_DIR),
                    preview_dir=str(PREVIEW_ROOT / tid),
                    engine=engine,
                    export_format=item.export_format,
                    skip_cover=item.skip_cover,
                    progress_cb=on_progress,
                    cancel_check=is_cancelled,
                    display_filename=item.filename,
                )

                with self.lock:
                    if tid in self.tasks:
                        t = self.tasks[tid]
                        t.status = "done"
                        t.stage = "done"
                        t.total_pages = res["total_pages"]
                        t.processed_pages = res["processed_pages"]
                        t.total_bubbles = res["total_bubbles"]
                        t.changed_bubbles = res["changed_bubbles"]
                        t.kfx_path = res["kfx_path"]
                        t.epub_path = res["epub_path"]
                        t.previews = res["previews"]
                        t.finished_at = time.time()
            except Exception as e:
                with self.lock:
                    if tid in self.tasks:
                        t = self.tasks[tid]
                        t.status = "cancelled" if t.cancelled else "error"
                        t.stage = t.status
                        t.error = str(e)
                        t.finished_at = time.time()
            finally:
                self.q.task_done()


manager = TaskManager()
app = FastAPI(title="Manga T2S Studio")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    return (BASE_DIR / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/api/status")
def api_status():
    return manager.snapshot()


@app.post("/api/upload")
async def api_upload(
    files: List[UploadFile] = File(...),
    export_format: str = Form("kfx"),
    opencc_config: str = Form("hk2s"),
    font_weight: str = Form("medium"),
    skip_cover: bool = Form(True),
):
    added = []
    for f in files:
        fname = os.path.basename(f.filename or "manga.epub")
        ext = os.path.splitext(fname)[1].lower()
        if ext not in (".kfx", ".kfx-zip", ".epub", ".mobi", ".azw3", ".azw", ".cbz", ".zip"):
            continue
        save_name = f"{uuid.uuid4().hex[:8]}_{fname}"
        save_path = UPLOAD_DIR / save_name
        with open(save_path, "wb") as out_f:
            while True:
                chunk = await f.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
        task = manager.add_task(
            filename=fname,
            input_path=str(save_path),
            export_format=export_format,
            opencc_config=opencc_config,
            font_weight=font_weight,
            skip_cover=skip_cover,
        )
        added.append(task.to_public_dict())
    if not added:
        raise HTTPException(status_code=400, detail="请上传 .kfx / .epub / .mobi / .azw3 / .cbz / .zip 格式的漫画文件")
    return {"added": added}


@app.post("/api/tasks/{tid}/cancel")
def api_cancel(tid: str):
    return {"ok": manager.cancel_task(tid)}


@app.post("/api/tasks/{tid}/retry")
def api_retry(tid: str):
    return {"ok": manager.retry_task(tid)}


@app.delete("/api/tasks/{tid}")
def api_delete(tid: str):
    return {"ok": manager.delete_task(tid)}


@app.post("/api/clear-finished")
def api_clear_finished():
    manager.clear_finished()
    return {"ok": True}


@app.get("/api/download/{tid}/{fmt}")
def api_download(tid: str, fmt: str):
    item = manager.tasks.get(tid)
    if not item:
        raise HTTPException(status_code=404, detail="任务不存在")
    path = item.kfx_path if fmt == "kfx" else item.epub_path
    if not path or not os.path.exists(path):
        raise HTTPException(status_code=404, detail="输出文件不存在")
    return FileResponse(path, filename=os.path.basename(path))


@app.get("/api/preview/{tid}/{filename}")
def api_preview(tid: str, filename: str):
    safe = os.path.basename(filename)
    p = PREVIEW_ROOT / tid / safe
    if not p.exists():
        raise HTTPException(status_code=404, detail="预览图不存在")
    return FileResponse(p)


@app.post("/api/open-output-dir")
def api_open_output_dir():
    subprocess.Popen(["open", str(OUTPUT_DIR)])
    return {"ok": True, "path": str(OUTPUT_DIR)}

import io
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from opencc import OpenCC
from PIL import Image, ImageDraw, ImageFont

try:
    import Vision
    from Foundation import NSData
    HAS_APPLE_VISION = True
except Exception:
    HAS_APPLE_VISION = False

from rapidocr_onnxruntime import RapidOCR

DEFAULT_FONT_CANDIDATES = [
    (os.path.expanduser("~/.local/share/fonts/NotoSansCJK.ttc"), 17),  # Noto Sans CJK SC Medium
    (os.path.expanduser("~/Library/Fonts/NotoSansCJK.ttc"), 17),
    ("/System/Library/Fonts/STHeiti Medium.ttc", 0),
    ("/System/Library/Fonts/PingFang.ttc", 0),
    (r"C:\Windows\Fonts\msyh.ttc", 0),       # Windows 微软雅黑
    (r"C:\Windows\Fonts\msyhbd.ttc", 0),     # Windows 微软雅黑 Bold
    (r"C:\Windows\Fonts\simhei.ttf", 0),     # Windows 黑体
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", 0),
    ("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc", 0),
]

FONT_WEIGHT_INDICES = {
    "regular": 27,
    "medium": 17,
    "bold": 37,
}


def resolve_sc_font(weight: str = "medium") -> Tuple[str, int]:
    idx = FONT_WEIGHT_INDICES.get(weight, 17)
    for path in [
        os.path.expanduser("~/.local/share/fonts/NotoSansCJK.ttc"),
        os.path.expanduser("~/Library/Fonts/NotoSansCJK.ttc"),
    ]:
        if os.path.exists(path):
            try:
                ImageFont.truetype(path, size=24, index=idx)
                return path, idx
            except Exception:
                pass
    for path, fidx in DEFAULT_FONT_CANDIDATES:
        if os.path.exists(path):
            return path, fidx
    raise RuntimeError("未找到可用的简体中文字体文件")


def _extract_cjk(text: str) -> str:
    return "".join(re.findall(r"[\u4e00-\u9fff]", text))


def _is_single_cjk(ch: str) -> bool:
    return len(ch) == 1 and ("\u4e00" <= ch <= "\u9fff")


@dataclass
class CharBox:
    # Coordinates relative to the text_bubble crop
    x1: int
    y1: int
    x2: int
    y2: int
    col_w: int
    col_center_x: int
    is_cjk_candidate: bool
    patch: np.ndarray


@dataclass
class BubbleResult:
    box: Tuple[int, int, int, int]
    orig_text: str
    simp_text: str
    changed: bool


@dataclass
class PageResult:
    image: Image.Image
    total_bubbles: int = 0
    changed_bubbles: int = 0
    rotated_deg: int = 0
    details: List[BubbleResult] = field(default_factory=list)


class MangaT2SEngine:
    """
    In-Place Character-Level Traditional-to-Simplified Manga Engine:
    - Detects white speech bubbles only (ignores SFX / text_free).
    - Auto-detects 90°/270° rotated double-page spreads, uprights them, processes, and rotates back.
    - Replaces ONLY verified Traditional Chinese characters in-place at their exact original coordinates.
    - Leaves ALL English words (e.g. King, IDEAL), numbers, brackets/quotes (「」), punctuation,
      and Simplified/same-form Chinese characters 100% untouched from the original scan!
    """

    def __init__(
        self,
        model_path: str,
        opencc_config: str = "hk2s",
        font_weight: str = "medium",
        white_threshold: float = 0.62,
        conf_threshold: float = 0.45,
        replace_ni_female: bool = True,
    ):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.white_threshold = white_threshold
        self.replace_ni_female = replace_ni_female
        self.opencc_config = opencc_config
        self.cc = OpenCC(opencc_config)
        self.font_path, self.font_index = resolve_sc_font(font_weight)
        self._font_cache = {}

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        self.detector = ort.InferenceSession(
            model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.rapid_ocr = RapidOCR()

    def set_options(
        self,
        opencc_config: Optional[str] = None,
        font_weight: Optional[str] = None,
        white_threshold: Optional[float] = None,
        replace_ni_female: Optional[bool] = None,
    ):
        if opencc_config and opencc_config != self.opencc_config:
            self.opencc_config = opencc_config
            self.cc = OpenCC(opencc_config)
        if font_weight:
            self.font_path, self.font_index = resolve_sc_font(font_weight)
            self._font_cache.clear()
        if white_threshold is not None:
            self.white_threshold = white_threshold
        if replace_ni_female is not None:
            self.replace_ni_female = replace_ni_female

    def _get_font(self, size: int) -> ImageFont.FreeTypeFont:
        size = max(10, int(size))
        if size not in self._font_cache:
            self._font_cache[size] = ImageFont.truetype(
                self.font_path, size=size, index=self.font_index
            )
        return self._font_cache[size]

    def convert_text(self, text: str) -> str:
        res = self.cc.convert(text)
        if self.replace_ni_female:
            res = res.replace("妳", "你")
        res = res.replace("甚么", "什么")
        return res

    def detect_bubbles(
        self, img: Image.Image
    ) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]]]:
        """Return (bubble_boxes, text_bubble_boxes). Ignores cls=2 (text_free / SFX)."""
        W, H = img.size
        resized = img.resize((640, 640), Image.BILINEAR)
        inp = np.array(resized, dtype=np.float32) / 255.0
        inp = np.transpose(inp, (2, 0, 1))[None, ...]

        labels, boxes, scores = self.detector.run(
            None,
            {
                "images": inp,
                "orig_target_sizes": np.array([[W, H]], dtype=np.int64),
            },
        )
        bubbles = []
        text_bubbles = []
        for cls_id, box, score in zip(labels[0], boxes[0], scores[0]):
            if score < self.conf_threshold:
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            x1 = max(0, min(W - 1, x1))
            y1 = max(0, min(H - 1, y1))
            x2 = max(x1 + 1, min(W, x2))
            y2 = max(y1 + 1, min(H, y2))
            if cls_id == 0:
                bubbles.append((x1, y1, x2, y2))
            elif cls_id == 1:
                text_bubbles.append((x1, y1, x2, y2))
        return bubbles, text_bubbles

    @staticmethod
    def _is_white_background(
        crop_rgb: np.ndarray, white_threshold: float
    ) -> Tuple[bool, Tuple[int, int, int]]:
        if crop_rgb.size == 0:
            return False, (255, 255, 255)
        gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
        white_mask = gray >= 205
        white_ratio = float(white_mask.mean())
        median_val = float(np.median(gray))
        if white_ratio < white_threshold or median_val < 215:
            return False, (255, 255, 255)
        white_pixels = crop_rgb[white_mask]
        if len(white_pixels) > 0:
            bg_rgb = tuple(int(v) for v in np.median(white_pixels, axis=0))
        else:
            bg_rgb = (255, 255, 255)
        return True, bg_rgb

    @staticmethod
    def _vision_ocr_strip(strip_rgb: np.ndarray) -> str:
        if not HAS_APPLE_VISION:
            return ""
        pil_img = Image.fromarray(strip_rgb)
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        raw = buf.getvalue()
        data = NSData.dataWithBytes_length_(raw, len(raw))
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLanguages_(["zh-Hant", "zh-Hans"])
        req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        req.setUsesLanguageCorrection_(True)
        ok, _ = handler.performRequests_error_([req], None)
        if not ok:
            return ""
        results = req.results() or []
        items = []
        for obs in results:
            cand = obs.topCandidates_(1)
            if cand:
                bb = obs.boundingBox()
                items.append((bb.origin.x, cand[0].string()))
        items.sort(key=lambda t: t[0])
        return "".join(t[1] for t in items).strip()

    def _segment_vertical_chars(self, crop_rgb: np.ndarray) -> Tuple[List[CharBox], np.ndarray]:
        """
        Segment a vertical Chinese speech bubble into ordered CharBoxes (right-to-left, top-to-bottom),
        preserving exact pixel coordinates and classifying which boxes are true square CJK candidates
        vs punctuation/quotes/rotated-English (which are strictly protected & untouched!).
        Also returns `protected_border_mask` so erasing never damages bubble outlines.
        """
        gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
        H, W = gray.shape
        bw = (gray < 175).astype(np.uint8)
        protected_mask = np.zeros_like(bw)

        if H > 10 and W > 10:
            num_labels, labels_im, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                lx = stats[i, cv2.CC_STAT_LEFT]
                ly = stats[i, cv2.CC_STAT_TOP]
                lw = stats[i, cv2.CC_STAT_WIDTH]
                lh = stats[i, cv2.CC_STAT_HEIGHT]
                touches_edge = (lx <= 1 or ly <= 1 or (lx + lw) >= W - 1 or (ly + lh) >= H - 1)
                if touches_edge:
                    protected_mask[labels_im == i] = 1
                    bw[labels_im == i] = 0
                elif area <= 3:
                    bw[labels_im == i] = 0

        col_proj = bw.sum(axis=0)
        raw_cols = []
        in_c = False
        start = 0
        for x, v in enumerate(col_proj):
            if v > 0 and not in_c:
                in_c = True
                start = x
            elif v == 0 and in_c:
                in_c = False
                raw_cols.append([start, x])
        if in_c:
            raw_cols.append([start, len(col_proj)])

        if not raw_cols:
            return [], protected_mask

        est_char_w = max(16, int(np.median([c[1] - c[0] for c in raw_cols])))
        merged_cols = []
        for c in raw_cols:
            if merged_cols:
                gap = c[0] - merged_cols[-1][1]
                combined_w = c[1] - merged_cols[-1][0]
                if gap <= max(3, int(est_char_w * 0.25)) and combined_w <= max(42, int(est_char_w * 1.45)):
                    merged_cols[-1][1] = c[1]
                    continue
            merged_cols.append(c)

        cols = [c for c in merged_cols if (c[1] - c[0]) >= 6]
        if not cols:
            return [], protected_mask

        # Typical column width across this bubble
        median_col_w = max(14, int(np.median([c[1] - c[0] for c in cols])))
        # Read right-to-left
        cols.reverse()

        char_boxes: List[CharBox] = []
        for cx1, cx2 in cols:
            col_w = cx2 - cx1
            col_bw = bw[:, cx1:cx2]
            col_rgb = crop_rgb[:, cx1:cx2]
            row_proj = col_bw.sum(axis=1)

            rows = []
            in_r = False
            rs = 0
            for y, v in enumerate(row_proj):
                if v > 0 and not in_r:
                    in_r = True
                    rs = y
                elif v == 0 and in_r:
                    in_r = False
                    rows.append([rs, y])
            if in_r:
                rows.append([rs, len(row_proj)])

            # Merge vertical fragments belonging to the same character (e.g. 麼, 說, 意, 語)
            ref_w = max(col_w, int(median_col_w * 0.85))
            merged_rows = []
            for r in rows:
                if merged_rows:
                    gap = r[0] - merged_rows[-1][1]
                    prev_h = merged_rows[-1][1] - merged_rows[-1][0]
                    cur_h = r[1] - r[0]
                    combined_h = r[1] - merged_rows[-1][0]
                    if gap <= max(5, int(ref_w * 0.35)) and combined_h <= max(ref_w * 1.28, 28):
                        if prev_h < ref_w * 0.92 or cur_h < ref_w * 0.65:
                            merged_rows[-1][1] = r[1]
                            continue
                merged_rows.append(r)

            col_center_x = (cx1 + cx2) // 2
            for ry1, ry2 in merged_rows:
                ch_h = ry2 - ry1
                if ch_h < 3:
                    continue

                # Compute tight horizontal bounds of ink inside this char cell
                sub_bw = bw[ry1:ry2, cx1:cx2]
                xs = np.where(sub_bw.sum(axis=0) > 0)[0]
                if len(xs) == 0:
                    continue
                tx1 = cx1 + int(xs[0])
                tx2 = cx1 + int(xs[-1]) + 1
                ch_w = tx2 - tx1

                # STRICT CJK CANDIDATE FILTER:
                # 1. Exclude tiny punctuation / quotes (「」︵︶，。、！？) -> height < 0.60 * ref_w or width < 0.45 * ref_w
                # 2. Exclude rotated English words / tall merged blocks (e.g. "King", "IDEAL") -> height > 1.40 * ref_w
                # 3. Exclude single thin strokes / exclamation marks -> aspect ratio too thin or too flat
                ink_area = int(sub_bw.sum())
                box_area = max(1, ch_w * ch_h)
                ink_density = ink_area / box_area

                is_cjk_cand = (
                    ch_h >= max(12, int(ref_w * 0.60))
                    and ch_h <= int(ref_w * 1.40)
                    and ch_w >= max(11, int(ref_w * 0.48))
                    and ch_w <= int(ref_w * 1.45)
                    and (0.55 <= (ch_h / max(ch_w, 1)) <= 1.75)
                    and ink_density >= 0.19
                )

                pad = 2
                py1, py2 = max(0, ry1 - pad), min(H, ry2 + pad)
                px1, px2 = max(0, tx1 - pad), min(W, tx2 + pad)
                patch = crop_rgb[py1:py2, px1:px2]

                char_boxes.append(
                    CharBox(
                        x1=tx1,
                        y1=ry1,
                        x2=tx2,
                        y2=ry2,
                        col_w=ref_w,
                        col_center_x=col_center_x,
                        is_cjk_candidate=is_cjk_cand,
                        patch=patch,
                    )
                )

        return char_boxes, protected_mask

    @staticmethod
    def _build_horizontal_strip(patches: List[np.ndarray], target_h: int = 56) -> np.ndarray:
        tiles = []
        for ch in patches:
            ch_h, ch_w = ch.shape[:2]
            scale = (target_h - 10) / max(ch_h, ch_w, 1)
            nw = max(4, int(round(ch_w * scale)))
            nh = max(4, int(round(ch_h * scale)))
            ch_res = cv2.resize(
                ch, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
            )
            canvas = np.full((target_h, target_h, 3), 255, dtype=np.uint8)
            oy = (target_h - nh) // 2
            ox = (target_h - nw) // 2
            canvas[oy : oy + nh, ox : ox + nw] = ch_res
            tiles.append(canvas)
        pad_lr = np.full((target_h, 36, 3), 255, dtype=np.uint8)
        return np.hstack([pad_lr] + tiles + [pad_lr])

    def _ocr_single_char_strict(self, patch: np.ndarray) -> Tuple[str, float]:
        """Fast & strict single-character recognition: RapidOCR first (~3ms), Vision verify only if Traditional CJK."""
        strip = self._build_horizontal_strip([patch], target_h=48)
        res, _ = self.rapid_ocr(strip, use_det=False, use_cls=False, use_rec=True)
        if not res:
            return "", 0.0
        r_txt, r_conf = res[0][0].strip(), float(res[0][1])
        if not _is_single_cjk(r_txt) or r_conf < 0.72:
            return "", 0.0
        # Fast exit: if RapidOCR already sees a high-conf Simplified/same-form char that doesn't change, skip Vision
        r_simp = self.convert_text(r_txt)
        if r_txt == r_simp and r_conf >= 0.85:
            return r_txt, r_conf
        # Otherwise verify with Apple Vision (Traditional Chinese specialist)
        v_txt = re.sub(r"\s+", "", self._vision_ocr_strip(strip))
        if _is_single_cjk(v_txt):
            if v_txt == r_txt:
                return v_txt, max(r_conf, 0.95)
            if self.convert_text(v_txt) == r_simp:
                return v_txt, max(r_conf, 0.85)
        if r_txt != r_simp and r_conf >= 0.90:
            return r_txt, r_conf
        return "", 0.0

    def _detect_spread_rotation(
        self, rgb_img: Image.Image, text_bubbles: List[Tuple[int, int, int, int]]
    ) -> int:
        W, H = rgb_img.size
        if W >= H or not text_bubbles:
            return 0

        significant = [b for b in text_bubbles if (b[2] - b[0]) >= 24 and (b[3] - b[1]) >= 24]
        if not significant:
            return 0
        wide_boxes = [b for b in significant if (b[2] - b[0]) > (b[3] - b[1]) * 1.18]
        is_candidate = (len(significant) >= 2 and len(wide_boxes) >= len(significant) * 0.6) or (
            len(significant) == 1
            and (significant[0][2] - significant[0][0]) > (significant[0][3] - significant[0][1]) * 1.5
        )
        if not is_candidate:
            return 0

        arr = np.array(rgb_img)
        wide_boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        probe_crop = None
        for b in wide_boxes[:3]:
            c = arr[b[1] : b[3], b[0] : b[2]]
            ok, _ = self._is_white_background(c, self.white_threshold)
            if ok:
                probe_crop = Image.fromarray(c)
                break
        if probe_crop is None:
            return 0

        def score_crop(pil_c: Image.Image) -> float:
            cboxes, _ = self._segment_vertical_chars(np.array(pil_c))
            cands = [cb.patch for cb in cboxes if cb.is_cjk_candidate]
            if not cands:
                return 0.0
            strip = self._build_horizontal_strip(cands, target_h=56)
            res, _ = self.rapid_ocr(strip, use_det=False, use_cls=False, use_rec=True)
            if not res:
                return 0.0
            txt, conf = res[0][0], float(res[0][1])
            return len(_extract_cjk(txt)) * conf

        s270 = score_crop(probe_crop.transpose(Image.ROTATE_270))
        s90 = score_crop(probe_crop.transpose(Image.ROTATE_90))
        if s270 == 0 and s90 == 0:
            return 270 if len(wide_boxes) >= 2 else 0
        return 270 if s270 >= s90 else 90

    def _erase_single_char(
        self,
        arr: np.ndarray,
        box: Tuple[int, int, int, int],
        cb: CharBox,
        protected_mask: np.ndarray,
        bg_rgb: Tuple[int, int, int],
    ):
        """Erase ONLY this single Traditional character's dark ink pixels, protecting bubble outlines."""
        bx1, by1, bx2, by2 = box
        h_roi, w_roi = by2 - by1, bx2 - bx1
        pad = 2
        lx1 = max(0, cb.x1 - pad)
        ly1 = max(0, cb.y1 - pad)
        lx2 = min(w_roi, cb.x2 + pad)
        ly2 = min(h_roi, cb.y2 + pad)

        sub_rgb = arr[by1 + ly1 : by1 + ly2, bx1 + lx1 : bx1 + lx2]
        if sub_rgb.size == 0:
            return
        gray = cv2.cvtColor(sub_rgb, cv2.COLOR_RGB2GRAY)
        ink = (gray < 205).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        ink = cv2.dilate(ink, kernel, iterations=1)

        prot_sub = protected_mask[ly1:ly2, lx1:lx2]
        if prot_sub.shape == ink.shape and prot_sub.any():
            prot_dil = cv2.dilate(prot_sub, kernel, iterations=1)
            ink[prot_dil > 0] = 0

        sub_rgb[ink > 0] = bg_rgb
        arr[by1 + ly1 : by1 + ly2, bx1 + lx1 : bx1 + lx2] = sub_rgb

    def _draw_single_char_inplace(
        self,
        draw: ImageDraw.ImageDraw,
        box: Tuple[int, int, int, int],
        cb: CharBox,
        simp_ch: str,
    ):
        """Draw the Simplified character at the exact center & size of the replaced Traditional char."""
        bx1, by1, _, _ = box
        ch_w = cb.x2 - cb.x1
        ch_h = cb.y2 - cb.y1
        # Match original character visual size cleanly
        fs = max(12, int(round(max(ch_w, ch_h, cb.col_w * 0.92) * 1.02)))
        font = self._get_font(fs)
        bbox = draw.textbbox((0, 0), simp_ch, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        # Align horizontally to column center, vertically to exact original char center
        cx = bx1 + cb.col_center_x
        cy = by1 + (cb.y1 + cb.y2) // 2
        dx = cx - tw // 2 - bbox[0]
        dy = cy - th // 2 - bbox[1]
        draw.text((dx, dy), simp_ch, fill=(18, 18, 18), font=font)

    def _process_upright_page(self, rgb_img: Image.Image) -> PageResult:
        arr = np.array(rgb_img)
        _, text_bubbles = self.detect_bubbles(rgb_img)

        valid_targets = []
        for tb in text_bubbles:
            x1, y1, x2, y2 = tb
            if (x2 - x1) < 16 or (y2 - y1) < 16:
                continue
            crop = arr[y1:y2, x1:x2]
            is_white, bg_rgb = self._is_white_background(crop, self.white_threshold)
            if not is_white:
                continue
            valid_targets.append((tb, bg_rgb))

        result = PageResult(image=rgb_img, total_bubbles=len(valid_targets))
        if not valid_targets:
            return result

        # Collect in-place single-character replacements across all white bubbles
        replacements: List[Tuple[Tuple[int, int, int, int], CharBox, str]] = []

        for tb, bg_rgb in valid_targets:
            x1, y1, x2, y2 = tb
            crop = arr[y1:y2, x1:x2]
            # Skip very wide single-line horizontal bubbles (usually pure English or numbers)
            if (x2 - x1) > (y2 - y1) * 1.8 and (y2 - y1) < 60:
                continue

            char_boxes, protected_mask = self._segment_vertical_chars(crop)
            cjk_cands = [cb for cb in char_boxes if cb.is_cjk_candidate]
            if not cjk_cands:
                continue

            # Pass 1: Context-aware OCR on ONLY the CJK candidate patches (quotes/brackets/King already excluded!)
            strip = self._build_horizontal_strip([cb.patch for cb in cjk_cands], target_h=56)
            v_text = re.sub(r"\s+", "", self._vision_ocr_strip(strip))
            v_cjk = _extract_cjk(v_text)

            # Fast pruning: if full-bubble Vision text has ZERO Traditional characters, skip immediately!
            if v_cjk and self.convert_text(v_cjk) == v_cjk and abs(len(v_cjk) - len(cjk_cands)) <= 2:
                result.details.append(BubbleResult(box=tb, orig_text=v_cjk, simp_text=v_cjk, changed=False))
                continue

            bubble_repls: List[Tuple[CharBox, str, str]] = []

            if len(v_cjk) == len(cjk_cands):
                # Perfect 1-to-1 alignment! Convert with full phrase context via OpenCC
                simp_cjk = self.convert_text(v_cjk)
                if len(simp_cjk) == len(cjk_cands):
                    for cb, oc, sc in zip(cjk_cands, v_cjk, simp_cjk):
                        if oc != sc and _is_single_cjk(oc) and _is_single_cjk(sc):
                            bubble_repls.append((cb, oc, sc))
            else:
                # Fallback: strict per-character verification (only replace when both engines / high conf confirm Traditional CJK!)
                for cb in cjk_cands:
                    oc, conf = self._ocr_single_char_strict(cb.patch)
                    if oc and conf >= 0.72:
                        sc = self.convert_text(oc)
                        if oc != sc and _is_single_cjk(sc):
                            bubble_repls.append((cb, oc, sc))

            orig_summary = "".join(r[1] for r in bubble_repls) if bubble_repls else v_cjk
            simp_summary = "".join(r[2] for r in bubble_repls) if bubble_repls else v_cjk
            changed = len(bubble_repls) > 0
            result.details.append(
                BubbleResult(box=tb, orig_text=orig_summary, simp_text=simp_summary, changed=changed)
            )
            if changed:
                result.changed_bubbles += 1
                for cb, oc, sc in bubble_repls:
                    self._erase_single_char(arr, tb, cb, protected_mask, bg_rgb)
                    replacements.append((tb, cb, sc))

        if not replacements:
            return result

        out_img = Image.fromarray(arr)
        draw = ImageDraw.Draw(out_img)
        for tb, cb, sc in replacements:
            self._draw_single_char_inplace(draw, tb, cb, sc)

        result.image = out_img
        return result

    def process_page(self, img: Image.Image) -> PageResult:
        rgb_img = img.convert("RGB")
        _, init_tbs = self.detect_bubbles(rgb_img)
        rot_needed = self._detect_spread_rotation(rgb_img, init_tbs)

        if rot_needed == 90:
            upright = rgb_img.transpose(Image.ROTATE_90)
            res = self._process_upright_page(upright)
            res.image = res.image.transpose(Image.ROTATE_270)
            res.rotated_deg = 90
            return res
        elif rot_needed == 270:
            upright = rgb_img.transpose(Image.ROTATE_270)
            res = self._process_upright_page(upright)
            res.image = res.image.transpose(Image.ROTATE_90)
            res.rotated_deg = 270
            return res

        return self._process_upright_page(rgb_img)

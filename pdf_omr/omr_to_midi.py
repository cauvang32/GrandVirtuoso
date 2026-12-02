"""Multi-Page PDF & Image Optical Music Recognition (HOMR Neural OMR -> Precision MIDI)."""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Callable, List, Optional, Set

from .musicxml_post import musicxml_to_precision_midi

SHEET_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")


def get_omr_info() -> dict:
    """Inspect OMR runtime & GPU availability without crashing."""
    cuda_ok = False
    rocm_ok = False
    providers: List[str] = []
    try:
        import onnxruntime as ort

        providers = list(ort.get_available_providers())
        cuda_ok = "CUDAExecutionProvider" in providers
        rocm_ok = "ROCMExecutionProvider" in providers
    except Exception:
        pass

    label = "CPU (ONNX Runtime)"
    if cuda_ok:
        label = "NVIDIA GPU (ONNX CUDA)"
    elif rocm_ok:
        label = "AMD GPU (ONNX ROCm)"

    return {
        "cuda_available": cuda_ok,
        "rocm_available": rocm_ok,
        "providers": providers,
        "display_label": label,
    }


def _parse_page_spec(pages: Optional[str], total_pages: int) -> List[int]:
    """Parse 1-based page range string ('all', '1-4', '1,3,5-7') into 0-based page indices."""
    if total_pages <= 0:
        return []
    if not pages or pages.strip().lower() in ("", "all", "*"):
        return list(range(total_pages))

    chosen: Set[int] = set()
    for part in pages.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            bounds = tok.split("-", 1)
            a = int(bounds[0].strip()) if bounds[0].strip() else 1
            b = int(bounds[1].strip()) if bounds[1].strip() else total_pages
            lo, hi = min(a, b), max(a, b)
            for p in range(max(1, lo), min(total_pages, hi) + 1):
                chosen.add(p - 1)
        else:
            p = int(tok)
            if 1 <= p <= total_pages:
                chosen.add(p - 1)
    result = sorted(chosen)
    return result if result else list(range(total_pages))


def _enhance_scan_image(img_path: str) -> None:
    """Normalize uneven camera/scan lighting and sharpen staff lines cleanly in-place."""
    import cv2
    import numpy as np

    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        return
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=21, sigmaY=21)
    norm = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    enhanced = clahe.apply(norm)
    bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    cv2.imwrite(img_path, bgr)


def _prepare_pages(
    input_path: str,
    stage_dir: str,
    pages: Optional[str],
    enhance_scan: bool,
) -> List[str]:
    low = input_path.lower()
    out_paths: List[str] = []

    if low.endswith(".pdf"):
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(input_path)
        try:
            total = len(doc)
            indices = _parse_page_spec(pages, total)
            for seq, p_idx in enumerate(indices, start=1):
                page = doc[p_idx]
                bitmap = page.render(scale=3.0)
                pil_img = bitmap.to_pil().convert("RGB")
                dst = os.path.join(stage_dir, f"page_{seq:04d}.png")
                pil_img.save(dst, format="PNG")
                if enhance_scan:
                    _enhance_scan_image(dst)
                out_paths.append(dst)
        finally:
            doc.close()
    elif low.endswith(SHEET_IMAGE_EXTS):
        from PIL import Image

        dst = os.path.join(stage_dir, "page_0001.png")
        with Image.open(input_path) as im:
            im.convert("RGB").save(dst, format="PNG")
        if enhance_scan:
            _enhance_scan_image(dst)
        out_paths.append(dst)
    else:
        raise ValueError(f"Unsupported sheet format: {input_path} (expected PDF or PNG/JPG image)")

    if not out_paths:
        raise RuntimeError("No pages rendered from sheet document")
    return out_paths


def _locate_musicxml_output(stage_dir: str, page_paths: List[str]) -> str:
    merged = os.path.join(stage_dir, f"merged_{os.path.basename(page_paths[0])}.musicxml")
    stem_merged = os.path.splitext(os.path.join(stage_dir, f"merged_{os.path.basename(page_paths[0])}"))[0] + ".musicxml"
    first_stem = os.path.splitext(page_paths[0])[0] + ".musicxml"

    for cand in (stem_merged, merged, first_stem):
        if os.path.isfile(cand) and os.path.getsize(cand) > 100:
            return cand

    found = sorted(glob.glob(os.path.join(stage_dir, "*.musicxml")))
    if found:
        return found[0]
    raise RuntimeError("HOMR completed without producing a .musicxml file")


def convert_sheet_to_midi(
    input_path: str,
    output_midi: Optional[str] = None,
    bpm: Optional[float] = None,
    pages: Optional[str] = None,
    enhance_scan: bool = False,
    save_musicxml: Optional[str] = None,
    device: str = "auto",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """Convert a PDF or image sheet score into a precision bar-locked MIDI + optional MusicXML."""
    t0 = time.perf_counter()
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input sheet file not found: {input_path}")

    if not output_midi:
        output_midi = os.path.splitext(input_path)[0] + "_OMR.mid"

    info = get_omr_info()
    if device == "cpu":
        gpu_flag = "no"
        dev_label = "CPU (ONNX Runtime)"
    elif device == "gpu":
        gpu_flag = "force"
        dev_label = info["display_label"]
    else:
        gpu_flag = "auto"
        dev_label = info["display_label"]

    if progress_cb:
        progress_cb(0.08, f"Rendering high-DPI sheet pages ({os.path.basename(input_path)})...")

    with tempfile.TemporaryDirectory() as tmpd:
        page_paths = _prepare_pages(input_path, tmpd, pages=pages, enhance_scan=enhance_scan)
        n_pages = len(page_paths)

        if progress_cb:
            progress_cb(
                0.28,
                f"Running HOMR Neural OMR Transformer on {n_pages} page(s) ({dev_label})...",
            )

        def _invoke_homr(flag: str) -> subprocess.CompletedProcess:
            cmd = [
                sys.executable,
                "-m",
                "homr.main",
                "--no-title",
                "--gpu",
                flag,
                *page_paths,
            ]
            return subprocess.run(cmd, cwd=tmpd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        proc = _invoke_homr(gpu_flag)
        if proc.returncode != 0 and gpu_flag != "no":
            # Automatic resilient CPU fallback if GPU/CUDA provider fails on user driver
            if progress_cb:
                progress_cb(0.35, "Retrying HOMR OMR on CPU...")
            proc = _invoke_homr("no")
            dev_label = "CPU (ONNX Runtime)"

        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
            raise RuntimeError(f"HOMR OMR engine failed (exit {proc.returncode}): {err_tail}")

        if progress_cb:
            progress_cb(0.76, "Parsing recognized score & locking barlines across staves...")

        xml_out = _locate_musicxml_output(tmpd, page_paths)
        saved_xml_path = None
        if save_musicxml:
            xml_dir = os.path.dirname(os.path.abspath(save_musicxml))
            if xml_dir:
                os.makedirs(xml_dir, exist_ok=True)
            shutil.copy2(xml_out, save_musicxml)
            saved_xml_path = os.path.abspath(save_musicxml)

        if progress_cb:
            progress_cb(0.88, "Synthesizing expressive timing, ties & MIDI tracks...")

        meta = musicxml_to_precision_midi(xml_out, output_midi, bpm_override=bpm)

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "type": "done",
        "progress": 1.0,
        "output_midi": os.path.abspath(output_midi),
        "output_musicxml": saved_xml_path,
        "pages": n_pages,
        "notes": meta["notes"],
        "tracks": meta["tracks"],
        "measures": meta["measures"],
        "bpm": meta["bpm"],
        "key": meta["key"],
        "time_sig": meta["time_sig"],
        "elapsed_sec": elapsed,
        "device": dev_label,
    }

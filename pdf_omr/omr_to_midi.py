"""Multi-Page PDF & Image Optical Music Recognition (HOMR Neural OMR -> Precision MIDI)."""

from __future__ import annotations

import copy
import os
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from typing import Callable, Dict, List, Optional, Tuple

from .musicxml_post import musicxml_to_precision_midi
from .sheet_metadata import SheetMetadata, extract_sheet_metadata, parse_key_override

SHEET_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")

_COF_SHARPS = ("F", "C", "G", "D", "A", "E", "B")
_COF_FLATS = ("B", "E", "A", "D", "G", "C", "F")


def _key_alter_for_step(step: str, fifths: int) -> int:
    if fifths > 0:
        return 1 if step in _COF_SHARPS[:fifths] else 0
    if fifths < 0:
        return -1 if step in _COF_FLATS[:-fifths] else 0
    return 0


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

    chosen = set()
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
            scale = 300.0 / 72.0  # Match HOMR's native 300 DPI training/inference resolution
            for seq, p_idx in enumerate(indices, start=1):
                page = doc[p_idx]
                bitmap = page.render(scale=scale)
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


def _rekey_measure_notes(measure: ET.Element, old_fifths: int, new_fifths: int) -> None:
    """Update un-accidentaled diatonic note pitches when fixing a stray OMR key signature."""
    if old_fifths == new_fifths:
        return
    for note_el in measure.findall("note"):
        if note_el.find("rest") is not None:
            continue
        if note_el.find("accidental") is not None:
            continue
        pitch_el = note_el.find("pitch")
        if pitch_el is None:
            continue
        step = (pitch_el.findtext("step") or "").strip().upper()
        if not step:
            continue
        alter_el = pitch_el.find("alter")
        cur_alt = int(alter_el.text) if (alter_el is not None and alter_el.text) else 0
        old_ks = _key_alter_for_step(step, old_fifths)
        if cur_alt != old_ks:
            continue
        new_ks = _key_alter_for_step(step, new_fifths)
        if new_ks == 0:
            if alter_el is not None:
                pitch_el.remove(alter_el)
        else:
            if alter_el is None:
                alter_el = ET.SubElement(pitch_el, "alter")
            alter_el.text = str(new_ks)


def _page_initial_fifths(root: ET.Element, part_idx: int = 0) -> Optional[int]:
    parts = root.findall("part")
    if part_idx >= len(parts):
        return None
    for m in parts[part_idx].findall("measure")[:2]:
        for k_el in m.findall("./attributes/key"):
            txt = k_el.findtext("fifths")
            if txt is not None:
                try:
                    return int(txt)
                except ValueError:
                    pass
    return None


def _reconcile_page_keys(
    roots: List[ET.Element],
    sheet_meta: Optional[SheetMetadata],
    key_override: Optional[Tuple[int, str, str]],
) -> Optional[int]:
    """Fix stray single-page OMR key-signature misreads using cross-page consensus or header hint."""
    n_pages = len(roots)
    if n_pages == 0:
        return None

    page_fifths: List[Optional[int]] = [_page_initial_fifths(r, 0) for r in roots]
    valid = [f for f in page_fifths if f is not None]
    target_fifths: Optional[int] = None

    if key_override is not None:
        target_fifths = key_override[0]
    elif valid:
        counts = Counter(valid)
        if sheet_meta is not None and sheet_meta.key_fifths is not None:
            if counts.get(sheet_meta.key_fifths, 0) >= 1 or counts.most_common(1)[0][0] == 0:
                target_fifths = sheet_meta.key_fifths
        if target_fifths is None:
            # Prefer non-zero majority if tied, else most common (Page 1 tiebreak)
            most_common = counts.most_common()
            top_freq = most_common[0][1]
            tied = [k for k, c in most_common if c == top_freq]
            if len(tied) > 1 and page_fifths[0] in tied:
                target_fifths = page_fifths[0]
            else:
                target_fifths = most_common[0][0]
    elif sheet_meta is not None and sheet_meta.key_fifths is not None:
        target_fifths = sheet_meta.key_fifths

    if target_fifths is None:
        return None

    # Repair pages whose initial key is an isolated stray error (or all pages if key_override set)
    for idx, root in enumerate(roots):
        cur_f = page_fifths[idx]
        if cur_f is None:
            cur_f = 0
        should_repair = False
        if key_override is not None:
            should_repair = cur_f != target_fifths
        elif cur_f != target_fifths:
            if n_pages == 1:
                should_repair = sheet_meta is not None and sheet_meta.key_fifths == target_fifths
            elif n_pages == 2:
                other = page_fifths[1 - idx]
                should_repair = other == target_fifths and cur_f == 0
            else:
                left = page_fifths[idx - 1] if idx > 0 else page_fifths[idx + 1]
                right = page_fifths[idx + 1] if idx + 1 < n_pages else page_fifths[idx - 1]
                should_repair = (left == right == target_fifths) or (
                    sheet_meta is not None and sheet_meta.key_fifths == target_fifths
                )

        if not should_repair:
            continue

        for part in root.findall("part"):
            measures = part.findall("measure")
            found_key_tag = False
            for m_idx, meas in enumerate(measures):
                # Stop rekeying if a later measure explicitly modulates to another key
                if m_idx > 0 and meas.find("./attributes/key") is not None:
                    break
                for k_el in meas.findall("./attributes/key"):
                    f_el = k_el.find("fifths")
                    if f_el is not None:
                        f_el.text = str(target_fifths)
                        found_key_tag = True
                _rekey_measure_notes(meas, cur_f, target_fifths)
            if not found_key_tag and measures:
                attrs = measures[0].find("attributes")
                if attrs is None:
                    attrs = ET.Element("attributes")
                    measures[0].insert(0, attrs)
                k_el = ET.SubElement(attrs, "key")
                ET.SubElement(k_el, "fifths").text = str(target_fifths)

    return target_fifths


def _inject_tempo_direction(measure: ET.Element, bpm: float, include_metronome: bool = True) -> None:
    """Insert a MusicXML <direction><metronome/><sound tempo/></direction> near start of measure."""
    direction = ET.Element("direction", placement="above")
    if include_metronome:
        dt = ET.SubElement(direction, "direction-type")
        met = ET.SubElement(dt, "metronome")
        ET.SubElement(met, "beat-unit").text = "quarter"
        ET.SubElement(met, "per-minute").text = str(int(round(bpm)) if abs(bpm - round(bpm)) < 0.05 else round(bpm, 1))
    else:
        dt = ET.SubElement(direction, "direction-type")
        ET.SubElement(dt, "words").text = f"Tempo = {int(round(bpm))}"
    ET.SubElement(direction, "sound", tempo=str(round(float(bpm), 2)))

    insert_at = 0
    for idx, ch in enumerate(list(measure)):
        if ch.tag in ("print", "attributes"):
            insert_at = idx + 1
    measure.insert(insert_at, direction)


def _merge_page_musicxmls(
    page_xml_paths: List[str],
    out_xml_path: str,
    sheet_meta: Optional[SheetMetadata] = None,
    key_override: Optional[Tuple[int, str, str]] = None,
    bpm_final: Optional[float] = None,
) -> str:
    """Merge per-page MusicXML files cleanly while preserving divisions, key, time & per-staff clefs."""
    if not page_xml_paths:
        raise RuntimeError("No per-page MusicXML files to merge")

    roots = [ET.parse(p).getroot() for p in page_xml_paths]
    _reconcile_page_keys(roots, sheet_meta, key_override)

    base_root = copy.deepcopy(roots[0])
    base_parts = base_root.findall("part")
    if not base_parts:
        raise RuntimeError("First MusicXML page contains no <part> elements")

    # Track per-part state accurately across ALL measures and pages (fixing homr.relieur bugs)
    part_states: List[Dict[str, object]] = []
    part_measure_counts: List[int] = []
    page_start_measures: Dict[int, int] = {1: 1}

    for p_idx, part in enumerate(base_parts):
        state: Dict[str, object] = {"div": None, "fifths": None, "time": None, "clefs": {}}
        measures = part.findall("measure")
        for seq_num, meas in enumerate(measures, start=1):
            meas.set("number", str(seq_num))
            for attr in meas.findall("attributes"):
                div_el = attr.find("divisions")
                if div_el is not None and div_el.text:
                    state["div"] = div_el.text
                key_el = attr.find("key")
                if key_el is not None and key_el.findtext("fifths") is not None:
                    state["fifths"] = key_el.findtext("fifths")
                time_el = attr.find("time")
                if time_el is not None:
                    state["time"] = (time_el.findtext("beats"), time_el.findtext("beat-type"))
                for clef_el in attr.findall("clef"):
                    c_num = clef_el.attrib.get("number", "1")
                    c_val = (clef_el.findtext("sign") or "", clef_el.findtext("line") or "")
                    clefs_map = state["clefs"]  # type: ignore[assignment]
                    clefs_map[c_num] = c_val
        part_states.append(state)
        part_measure_counts.append(len(measures))

    for page_idx, extra_root in enumerate(roots[1:], start=2):
        extra_parts = extra_root.findall("part")
        if part_measure_counts:
            page_start_measures[page_idx] = part_measure_counts[0] + 1

        for p_idx, base_part in enumerate(base_parts):
            if p_idx >= len(extra_parts):
                continue
            state = part_states[p_idx]
            clefs_map = state["clefs"]  # type: ignore[assignment]
            extra_measures = extra_parts[p_idx].findall("measure")

            for m_offset, raw_meas in enumerate(extra_measures):
                meas = copy.deepcopy(raw_meas)
                part_measure_counts[p_idx] += 1
                meas.set("number", str(part_measure_counts[p_idx]))

                attrs_to_remove: List[ET.Element] = []
                for attr in list(meas.findall("attributes")):
                    div_el = attr.find("divisions")
                    if div_el is not None and div_el.text:
                        if m_offset == 0 and div_el.text == state["div"]:
                            attr.remove(div_el)
                        else:
                            state["div"] = div_el.text

                    for key_el in list(attr.findall("key")):
                        f_txt = key_el.findtext("fifths")
                        if m_offset == 0 and f_txt == state["fifths"]:
                            attr.remove(key_el)
                        elif f_txt is not None:
                            state["fifths"] = f_txt

                    for time_el in list(attr.findall("time")):
                        t_pair = (time_el.findtext("beats"), time_el.findtext("beat-type"))
                        if m_offset == 0 and t_pair == state["time"]:
                            attr.remove(time_el)
                        else:
                            state["time"] = t_pair

                    for clef_el in list(attr.findall("clef")):
                        c_num = clef_el.attrib.get("number", "1")
                        c_val = (clef_el.findtext("sign") or "", clef_el.findtext("line") or "")
                        if m_offset == 0 and clefs_map.get(c_num) == c_val:
                            attr.remove(clef_el)
                        else:
                            clefs_map[c_num] = c_val

                    if len(attr) == 0:
                        attrs_to_remove.append(attr)
                for attr in attrs_to_remove:
                    meas.remove(attr)

                base_part.append(meas)

    # Inject recognized or user-specified tempo directions into part 0
    eff_bpm = bpm_final if (bpm_final is not None and bpm_final > 0) else (
        sheet_meta.bpm if sheet_meta is not None else None
    )
    if base_parts:
        p0_measures = base_parts[0].findall("measure")
        if p0_measures:
            if eff_bpm is not None and eff_bpm > 0:
                existing_sound = p0_measures[0].find(".//sound[@tempo]")
                if existing_sound is None:
                    _inject_tempo_direction(p0_measures[0], eff_bpm, include_metronome=True)
            if sheet_meta is not None and sheet_meta.page_tempos:
                prev_bpm = eff_bpm
                for pg_num, pg_bpm in sorted(sheet_meta.page_tempos.items()):
                    if pg_num <= 1:
                        continue
                    if prev_bpm is not None and abs(pg_bpm - prev_bpm) < 2.0:
                        continue
                    m_idx = page_start_measures.get(pg_num, 0) - 1
                    if 0 < m_idx < len(p0_measures):
                        _inject_tempo_direction(p0_measures[m_idx], pg_bpm, include_metronome=False)
                        prev_bpm = pg_bpm

    out_dir = os.path.dirname(os.path.abspath(out_xml_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    ET.ElementTree(base_root).write(out_xml_path, encoding="UTF-8", xml_declaration=True)
    return out_xml_path


def _run_homr_per_page(
    page_paths: List[str],
    gpu_mode: str,
    dev_label: str,
    progress_cb: Optional[Callable[[float, str], None]],
) -> Tuple[List[str], str]:
    """Run HOMR in-process across rendered pages with real per-page progress & CPU fallback."""
    import onnxruntime as ort
    from homr.main import ProcessingConfig, download_weights, process_image
    from homr.music_xml_generator import XmlGeneratorArguments
    from homr.onnx_providers import coreml_available, cuda_available, rocm_available

    ort.set_default_logger_severity(3)

    if gpu_mode == "no":
        tr_gpu = False
        seg_gpu = False
    elif gpu_mode == "force":
        tr_gpu = True
        seg_gpu = True
    else:
        has_tr = cuda_available() or rocm_available()
        tr_gpu = has_tr
        seg_gpu = has_tr or coreml_available()

    def _run_all(use_tr_gpu: bool, use_seg_gpu: bool, label: str) -> List[str]:
        download_weights(use_seg_gpu, use_tr_gpu, False)
        cfg = ProcessingConfig(
            enable_debug=False,
            enable_cache=False,
            write_staff_positions=False,
            read_staff_positions=False,
            selected_staff=-1,
            transformer_use_gpu=use_tr_gpu,
            segnet_use_gpu=use_seg_gpu,
            coreml_encoder=False,
            title_detection=False,
        )
        xml_args = XmlGeneratorArguments()
        out_xmls: List[str] = []
        total = len(page_paths)
        for idx, img_p in enumerate(page_paths, start=1):
            if progress_cb:
                frac = 0.16 + 0.56 * ((idx - 1) / max(1, total))
                progress_cb(frac, f"Recognizing page {idx}/{total} with HOMR ({label})...")
            xml_p = process_image(img_p, cfg, xml_args)
            out_xmls.append(xml_p)
        return out_xmls

    try:
        return _run_all(tr_gpu, seg_gpu, dev_label), dev_label
    except Exception:
        if gpu_mode != "no" and (tr_gpu or seg_gpu):
            if progress_cb:
                progress_cb(0.22, "GPU inference unavailable — retrying HOMR OMR on CPU...")
            cpu_label = "CPU (ONNX Runtime)"
            return _run_all(False, False, cpu_label), cpu_label
        raise


def convert_sheet_to_midi(
    input_path: str,
    output_midi: Optional[str] = None,
    bpm: Optional[float] = None,
    pages: Optional[str] = None,
    enhance_scan: bool = False,
    save_musicxml: Optional[str] = None,
    device: str = "auto",
    key_override: Optional[str] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """Convert a PDF or image sheet score into a precision bar-locked MIDI + optional MusicXML."""
    t0 = time.perf_counter()
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input sheet file not found: {input_path}")

    if not output_midi:
        output_midi = os.path.splitext(input_path)[0] + "_OMR.mid"

    parsed_key_override = parse_key_override(key_override)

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
        progress_cb(0.05, f"Reading printed tempo & key metadata ({os.path.basename(input_path)})...")

    sheet_meta = extract_sheet_metadata(input_path, pages=pages, use_ocr=True)
    effective_bpm: Optional[float] = float(bpm) if (bpm is not None and bpm > 0) else sheet_meta.bpm
    bpm_source = "user" if (bpm is not None and bpm > 0) else (sheet_meta.bpm_source or "default")

    if progress_cb:
        progress_cb(0.12, "Rendering 300 DPI sheet pages...")

    with tempfile.TemporaryDirectory() as tmpd:
        page_paths = _prepare_pages(input_path, tmpd, pages=pages, enhance_scan=enhance_scan)
        n_pages = len(page_paths)

        page_xmls, dev_label = _run_homr_per_page(page_paths, gpu_flag, dev_label, progress_cb)

        if progress_cb:
            progress_cb(0.76, "Reconciling keys, divisions & barlines across all pages...")

        merged_xml = os.path.join(tmpd, "merged_score.musicxml")
        _merge_page_musicxmls(
            page_xmls,
            merged_xml,
            sheet_meta=sheet_meta,
            key_override=parsed_key_override,
            bpm_final=effective_bpm,
        )

        saved_xml_path = None
        if save_musicxml:
            xml_dir = os.path.dirname(os.path.abspath(save_musicxml))
            if xml_dir:
                os.makedirs(xml_dir, exist_ok=True)
            import shutil

            shutil.copy2(merged_xml, save_musicxml)
            saved_xml_path = os.path.abspath(save_musicxml)

        if progress_cb:
            progress_cb(0.88, "Detecting major/minor key, ties, dynamics & writing MIDI...")

        key_hint = None
        if sheet_meta.key_fifths is not None and sheet_meta.key_mode:
            key_hint = (sheet_meta.key_fifths, sheet_meta.key_mode, sheet_meta.key_label or "")

        meta = musicxml_to_precision_midi(
            merged_xml,
            output_midi,
            bpm_override=bpm if (bpm is not None and bpm > 0) else None,
            key_hint=key_hint,
            mode_hint=sheet_meta.key_mode,
            key_override=parsed_key_override,
            time_sig_hint=sheet_meta.time_sig,
        )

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
        "bpm_source": bpm_source,
        "key": meta["key"],
        "key_label": meta["key_label"],
        "time_sig": meta["time_sig"],
        "elapsed_sec": elapsed,
        "device": dev_label,
    }

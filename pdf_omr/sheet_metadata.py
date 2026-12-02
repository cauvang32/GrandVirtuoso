"""Fast Sheet Music Header & Tempo / Key / Time-Signature Metadata Extractor (PDF Text + RapidOCR)."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

_FIFTHS_TO_MAJOR: Dict[int, str] = {
    -7: "Cb Major",
    -6: "Gb Major",
    -5: "Db Major",
    -4: "Ab Major",
    -3: "Eb Major",
    -2: "Bb Major",
    -1: "F Major",
    0: "C Major",
    1: "G Major",
    2: "D Major",
    3: "A Major",
    4: "E Major",
    5: "B Major",
    6: "F# Major",
    7: "C# Major",
}

_FIFTHS_TO_MINOR: Dict[int, str] = {
    -7: "Ab Minor",
    -6: "Eb Minor",
    -5: "Bb Minor",
    -4: "F Minor",
    -3: "C Minor",
    -2: "G Minor",
    -1: "D Minor",
    0: "A Minor",
    1: "E Minor",
    2: "B Minor",
    3: "F# Minor",
    4: "C# Minor",
    5: "G# Minor",
    6: "D# Minor",
    7: "A# Minor",
}

_MAJOR_TONIC_TO_FIFTHS: Dict[str, int] = {
    "cb": -7,
    "gb": -6,
    "db": -5,
    "ab": -4,
    "eb": -3,
    "bb": -2,
    "f": -1,
    "c": 0,
    "g": 1,
    "d": 2,
    "a": 3,
    "e": 4,
    "b": 5,
    "f#": 6,
    "c#": 7,
    "g#": -4,
    "d#": -3,
    "a#": -2,
}

_MINOR_TONIC_TO_FIFTHS: Dict[str, int] = {
    "ab": -7,
    "eb": -6,
    "bb": -5,
    "f": -4,
    "c": -3,
    "g": -2,
    "d": -1,
    "a": 0,
    "e": 1,
    "b": 2,
    "f#": 3,
    "c#": 4,
    "g#": 5,
    "d#": 6,
    "a#": 7,
    "db": 4,
    "gb": 3,
}

_TEMPO_WORDS: Tuple[Tuple[str, float], ...] = (
    ("prestissimo", 192.0),
    ("presto", 176.0),
    ("vivacissimo", 168.0),
    ("vivace", 154.0),
    ("allegro molto", 148.0),
    ("allegro", 132.0),
    ("allegretto", 116.0),
    ("con moto", 116.0),
    ("moderato", 108.0),
    ("andantino", 90.0),
    ("maestoso", 84.0),
    ("andante", 82.0),
    ("ballad", 72.0),
    ("adagio", 66.0),
    ("larghetto", 60.0),
    ("lento", 56.0),
    ("largo", 48.0),
)

_OCR_READER = None


@dataclass
class SheetMetadata:
    bpm: Optional[float] = None
    bpm_source: str = ""
    key_fifths: Optional[int] = None
    key_mode: Optional[str] = None
    key_label: Optional[str] = None
    time_sig: Optional[Tuple[int, int]] = None
    total_pages: int = 1
    page_tempos: Dict[int, float] = field(default_factory=dict)


def _normalize_tonic(raw: str) -> str:
    s = (raw or "").strip()
    s = s.replace("♭", "b").replace("♯", "#")
    s = re.sub(r"-flat$", "b", s, flags=re.IGNORECASE)
    s = re.sub(r"-sharp$", "#", s, flags=re.IGNORECASE)
    return s.lower()


def key_fifths_to_label(fifths: int, mode: str = "major") -> str:
    fifths = max(-7, min(7, int(fifths)))
    if (mode or "").lower().startswith("min"):
        return _FIFTHS_TO_MINOR.get(fifths, "A Minor")
    return _FIFTHS_TO_MAJOR.get(fifths, "C Major")


def parse_key_override(spec: Optional[str]) -> Optional[Tuple[int, str, str]]:
    """Parse user/header key string like 'F Major', 'E Minor', 'Em', 'Db' into (fifths, mode, label)."""
    if not spec:
        return None
    clean = spec.strip()
    if not clean or clean.lower().startswith("auto"):
        return None

    m = re.match(
        r"^([A-G](?:[#♯b♭]|-flat|-sharp)?)\s*(major|minor|maj|min|m)?$",
        clean,
        flags=re.IGNORECASE,
    )
    if not m:
        return None

    tonic = _normalize_tonic(m.group(1))
    mod = (m.group(2) or "").lower()
    is_minor = mod in ("minor", "min", "m")
    if is_minor:
        if tonic not in _MINOR_TONIC_TO_FIFTHS:
            return None
        fifths = _MINOR_TONIC_TO_FIFTHS[tonic]
        return (fifths, "minor", key_fifths_to_label(fifths, "minor"))

    if tonic not in _MAJOR_TONIC_TO_FIFTHS:
        return None
    fifths = _MAJOR_TONIC_TO_FIFTHS[tonic]
    return (fifths, "major", key_fifths_to_label(fifths, "major"))


def _parse_tempo_from_text(text: str, allow_words: bool = True) -> Tuple[Optional[float], str]:
    """Extract quarter-note BPM from metronome marks ('= 167', 'BPM 120') or tempo words."""
    if not text:
        return None, ""

    # 1. Explicit beat-unit multipliers
    dotted_q = re.search(r"(?:♩|q|\u2669|\ue1d5)\s*\.\s*=\s*(\d{2,3}(?:\.\d+)?)", text)
    if dotted_q:
        val = float(dotted_q.group(1)) * 1.5
        if 30.0 <= val <= 260.0:
            return round(val, 1), "metronome"

    half_m = re.search(r"(?:𝅗𝅥|\ue1d3|\bh)\s*=\s*(\d{2,3}(?:\.\d+)?)", text)
    if half_m:
        val = float(half_m.group(1)) * 2.0
        if 30.0 <= val <= 260.0:
            return round(val, 1), "metronome"

    eighth_m = re.search(r"(?:♪|\u266a|\ue1d7|\be)\s*=\s*(\d{2,3}(?:\.\d+)?)", text)
    if eighth_m:
        val = float(eighth_m.group(1)) * 0.5
        if 30.0 <= val <= 260.0:
            return round(val, 1), "metronome"

    # 2. Standard quarter = N (handles LilyPond/MuseScore control glyphs or plain '= 167')
    for m in re.finditer(r"(?:^|[\s\x00-\x1f♩q\u2669\ue1d5])=\s*(\d{2,3}(?:\.\d+)?)\b", text):
        val = float(m.group(1))
        if 30.0 <= val <= 260.0:
            return round(val, 1), "metronome"

    # 3. Explicit BPM label
    for pat in (r"\bBPM\s*[:=]?\s*(\d{2,3}(?:\.\d+)?)\b", r"\b(\d{2,3}(?:\.\d+)?)\s*BPM\b"):
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            val = float(m.group(1))
            if 30.0 <= val <= 260.0:
                return round(val, 1), "metronome"

    # 4. Classical Italian/English tempo directions (Page 1 header/opening only)
    if allow_words:
        low = text.lower()
        for word, default_bpm in _TEMPO_WORDS:
            if re.search(rf"\b{re.escape(word)}\b", low):
                return default_bpm, "tempo_word"

    return None, ""


def _parse_key_from_text(text: str) -> Tuple[Optional[int], Optional[str], Optional[str]]:
    if not text:
        return None, None, None
    m = re.search(
        r"\b([A-G](?:[#♯b♭]|-flat|-sharp)?)\s+(Major|Minor|maj|min)\b",
        text,
        flags=re.IGNORECASE,
    )
    if not m:
        return None, None, None
    parsed = parse_key_override(f"{m.group(1)} {m.group(2)}")
    if parsed is None:
        return None, None, None
    return parsed


def _parse_time_sig_from_text(text: str) -> Optional[Tuple[int, int]]:
    if not text:
        return None
    for m in re.finditer(r"(?:^|[\s•|:\-])(\d{1,2})\s*/\s*(\d{1,2})(?=$|[\s•|,\.\-])", text):
        num = int(m.group(1))
        den = int(m.group(2))
        if 1 <= num <= 12 and den in (2, 4, 8, 16):
            return (num, den)
    return None


def _get_ocr_reader():
    global _OCR_READER
    if _OCR_READER is None:
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
        from rapidocr import RapidOCR

        with contextlib.redirect_stdout(sys.stderr):
            _OCR_READER = RapidOCR(params={"Global.log_level": "error"})
    return _OCR_READER


def _ocr_header_text(img_bgr) -> str:
    try:
        reader = _get_ocr_reader()
        h, _w = img_bgr.shape[:2]
        crop = img_bgr[: max(64, int(h * 0.34)), :]
        with contextlib.redirect_stdout(sys.stderr):
            res = reader(crop)
        if res and getattr(res, "txts", None):
            return "\n".join(str(t) for t in res.txts if t)
    except Exception:
        pass
    return ""


def _selected_page_indices(pages: Optional[str], total_pages: int) -> List[int]:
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
    return sorted(chosen) if chosen else list(range(total_pages))


def extract_sheet_metadata(
    input_path: str,
    pages: Optional[str] = None,
    use_ocr: bool = True,
) -> SheetMetadata:
    """Extract printed tempo (BPM), key mode/label, and time signature via PDF text + RapidOCR."""
    meta = SheetMetadata()
    if not os.path.isfile(input_path):
        return meta

    low = input_path.lower()
    if low.endswith(".pdf"):
        try:
            import cv2
            import numpy as np
            import pypdfium2 as pdfium

            doc = pdfium.PdfDocument(input_path)
            try:
                total = len(doc)
                meta.total_pages = total
                indices = _selected_page_indices(pages, total)
                first_page_img = None

                for seq, p_idx in enumerate(indices, start=1):
                    tp = doc[p_idx].get_textpage()
                    txt = tp.get_text_range() or ""
                    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
                    header_txt = "\n".join(lines[:14])

                    if seq == 1:
                        bpm_val, bpm_src = _parse_tempo_from_text(header_txt, allow_words=True)
                        if bpm_val is None:
                            bpm_val, bpm_src = _parse_tempo_from_text(txt, allow_words=True)
                        if bpm_val is not None:
                            meta.bpm = bpm_val
                            meta.bpm_source = "pdf_text" if bpm_src == "metronome" else "tempo_word"

                        fifths, mode, k_lbl = _parse_key_from_text(header_txt)
                        if k_lbl:
                            meta.key_fifths = fifths
                            meta.key_mode = mode
                            meta.key_label = k_lbl
                        elif meta.key_mode is None:
                            mode_only = re.search(r"\b(Major|Minor)\b", header_txt, flags=re.IGNORECASE)
                            if mode_only:
                                meta.key_mode = mode_only.group(1).lower()

                        ts = _parse_time_sig_from_text(header_txt)
                        if ts:
                            meta.time_sig = ts

                        if use_ocr and (meta.bpm is None or meta.bpm_source == "tempo_word" or meta.key_label is None):
                            bmp = doc[p_idx].render(scale=3.0)
                            rgb = np.array(bmp.to_pil().convert("RGB"))
                            first_page_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    else:
                        # Detect explicit metronome changes on subsequent pages (numeric markings only)
                        p_bpm, p_src = _parse_tempo_from_text(txt, allow_words=False)
                        if p_bpm is not None and p_src == "metronome":
                            meta.page_tempos[seq] = p_bpm

                if use_ocr and first_page_img is not None:
                    ocr_txt = _ocr_header_text(first_page_img)
                    if ocr_txt:
                        if meta.bpm is None or meta.bpm_source == "tempo_word":
                            o_bpm, o_src = _parse_tempo_from_text(ocr_txt, allow_words=True)
                            if o_bpm is not None and (meta.bpm is None or o_src == "metronome"):
                                meta.bpm = o_bpm
                                meta.bpm_source = "ocr" if o_src == "metronome" else "tempo_word"
                        if meta.key_label is None:
                            fifths, mode, k_lbl = _parse_key_from_text(ocr_txt)
                            if k_lbl:
                                meta.key_fifths = fifths
                                meta.key_mode = mode
                                meta.key_label = k_lbl
                        if meta.time_sig is None:
                            ts = _parse_time_sig_from_text(ocr_txt)
                            if ts:
                                meta.time_sig = ts
            finally:
                doc.close()
        except Exception:
            pass
    else:
        meta.total_pages = 1
        if use_ocr:
            try:
                import cv2

                img = cv2.imread(input_path, cv2.IMREAD_COLOR)
                if img is not None:
                    ocr_txt = _ocr_header_text(img)
                    if ocr_txt:
                        o_bpm, o_src = _parse_tempo_from_text(ocr_txt, allow_words=True)
                        if o_bpm is not None:
                            meta.bpm = o_bpm
                            meta.bpm_source = "ocr" if o_src == "metronome" else "tempo_word"
                        fifths, mode, k_lbl = _parse_key_from_text(ocr_txt)
                        if k_lbl:
                            meta.key_fifths = fifths
                            meta.key_mode = mode
                            meta.key_label = k_lbl
                        ts = _parse_time_sig_from_text(ocr_txt)
                        if ts:
                            meta.time_sig = ts
            except Exception:
                pass

    return meta

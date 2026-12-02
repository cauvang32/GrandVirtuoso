"""CLI & streaming JSON worker for Neural PDF/Image Sheet Music -> MIDI & MusicXML."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pdf_omr.omr_to_midi import convert_sheet_to_midi, get_omr_info  # noqa: E402
from pdf_omr.sheet_metadata import extract_sheet_metadata  # noqa: E402


def _emit(json_mode: bool, progress: float, stage: str, **extra) -> None:
    if json_mode:
        payload = {"type": "progress", "progress": round(progress, 3), "stage": stage}
        payload.update(extra)
        print(json.dumps(payload), flush=True)
    else:
        print(f"[{int(progress * 100):3d}%] {stage}", flush=True)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="grandvirtuoso-omr",
        description="GrandVirtuoso Neural PDF/Image Sheet Music to MIDI & MusicXML Converter",
    )
    parser.add_argument("input_sheet", nargs="?", help="Input PDF or sheet image (.pdf, .png, .jpg, ...)")
    parser.add_argument("output_midi", nargs="?", help="Output MIDI path (.mid)")
    parser.add_argument("--bpm", type=float, default=None, help="Override tempo in BPM (default: auto from score)")
    parser.add_argument("--key", default=None, help="Override key signature (e.g. 'F Major', 'E Minor', 'Db Major')")
    parser.add_argument("--pages", default=None, help="1-based page range, e.g. '1-4' or '1,3,5' (default: all)")
    parser.add_argument("--enhance-scan", action="store_true", help="Normalize uneven lighting on phone photos/scans")
    parser.add_argument("--musicxml", action="store_true", help="Also save recognized editable .musicxml file")
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    parser.add_argument("--json-progress", action="store_true")
    parser.add_argument("--omr-info", action="store_true")
    parser.add_argument("--inspect-sheet", action="store_true", help="Print detected sheet tempo, key & page count as JSON")

    args = parser.parse_args(argv)
    if args.omr_info:
        print(json.dumps(get_omr_info()), flush=True)
        return 0

    if not args.input_sheet:
        parser.error("input_sheet is required unless --omr-info is specified")

    if args.inspect_sheet:
        meta = extract_sheet_metadata(args.input_sheet, pages=args.pages, use_ocr=True)
        print(
            json.dumps(
                {
                    "bpm": meta.bpm,
                    "bpm_source": meta.bpm_source,
                    "key_label": meta.key_label,
                    "key_mode": meta.key_mode,
                    "time_sig": f"{meta.time_sig[0]}/{meta.time_sig[1]}" if meta.time_sig else None,
                    "total_pages": meta.total_pages,
                }
            ),
            flush=True,
        )
        return 0

    out_mid = args.output_midi or (os.path.splitext(args.input_sheet)[0] + "_OMR.mid")
    out_xml = (os.path.splitext(out_mid)[0] + ".musicxml") if args.musicxml else None

    try:
        summary = convert_sheet_to_midi(
            input_path=args.input_sheet,
            output_midi=out_mid,
            bpm=args.bpm,
            pages=args.pages,
            enhance_scan=args.enhance_scan,
            save_musicxml=out_xml,
            device=args.device,
            key_override=args.key,
            progress_cb=lambda p, msg: _emit(args.json_progress, p, msg),
        )
        if args.json_progress:
            print(json.dumps(summary), flush=True)
        else:
            key_disp = summary.get("key_label") or summary["key"]
            print(
                f"Done in {summary['elapsed_sec']}s ({summary['device']}): "
                f"{summary['notes']} notes across {summary['measures']} bars ({key_disp}, "
                f"{summary['time_sig']}, {summary['bpm']} BPM) -> {summary['output_midi']}",
                flush=True,
            )
        return 0
    except Exception as exc:
        if args.json_progress:
            print(json.dumps({"type": "error", "error": str(exc)}), flush=True)
        else:
            print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Pure-Python multi-track Standard MIDI File (Format 1) exporter for FL Studio / DAW stems."""

from __future__ import annotations

import bisect
import math
import os
import re
import struct
from typing import Dict, List, Optional, Set, Tuple

from .midi_parser import GM_INSTRUMENTS, MidiEvent, ParsedMidi, TrackInfo


def _encode_vlq(val: int) -> bytes:
    val = max(0, int(val))
    buf = [val & 0x7F]
    val >>= 7
    while val > 0:
        buf.append((val & 0x7F) | 0x80)
        val >>= 7
    buf.reverse()
    return bytes(buf)


def _sanitize_filename(name: str) -> str:
    clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" ._")
    clean = re.sub(r"\s+", "_", clean)
    return clean[:64] or "Track"


def _build_tempo_converter(parsed: ParsedMidi) -> Tuple[int, List[Tuple[int, int]], List[Tuple[int, int, int]]]:
    ppq = max(1, int(parsed.ppq) if parsed.ppq > 0 else 480)
    if parsed.tempo_events:
        tempos = sorted(parsed.tempo_events, key=lambda x: x[0])
    else:
        bpm = max(30.0, min(260.0, float(parsed.initial_bpm or 120.0)))
        tempos = [(0, int(round(60_000_000.0 / bpm)))]
    if tempos[0][0] != 0:
        tempos.insert(0, (0, tempos[0][1]))

    if parsed.timesig_events:
        timesigs = sorted(parsed.timesig_events, key=lambda x: x[0])
    else:
        num, den = parsed.time_sig if parsed.time_sig else (4, 4)
        timesigs = [(0, max(1, int(num)), max(1, int(den)))]
    if timesigs[0][0] != 0:
        timesigs.insert(0, (0, timesigs[0][1], timesigs[0][2]))
    return ppq, tempos, timesigs


def _build_sec_to_tick_fn(ppq: int, tempos: List[Tuple[int, int]]):
    segs_tick: List[int] = []
    segs_sec: List[float] = []
    segs_spt: List[float] = []
    cur_t = 0
    cur_s = 0.0
    cur_us = tempos[0][1]
    for tick, us in tempos:
        spt = max(1e-9, cur_us / 1_000_000.0 / ppq)
        cur_s += (tick - cur_t) * spt
        cur_t = tick
        cur_us = us
        segs_tick.append(tick)
        segs_sec.append(cur_s)
        segs_spt.append(max(1e-9, cur_us / 1_000_000.0 / ppq))

    def sec_to_tick(sec: float) -> int:
        s = max(0.0, float(sec))
        idx = bisect.bisect_right(segs_sec, s) - 1
        if idx < 0:
            idx = 0
        return max(0, int(round(segs_tick[idx] + (s - segs_sec[idx]) / segs_spt[idx])))

    return sec_to_tick


def _encode_meta_track(
    title: str,
    tempos: List[Tuple[int, int]],
    timesigs: List[Tuple[int, int, int]],
    key_sig: Optional[Tuple[int, int]],
) -> bytes:
    events: List[Tuple[int, int, bytes]] = []
    title_bytes = title.encode("utf-8", errors="replace")[:255]
    if title_bytes:
        events.append((0, 0, b"\xFF\x03" + _encode_vlq(len(title_bytes)) + title_bytes))

    for tick, us_per_q in tempos:
        us = max(100_000, min(16_777_215, int(us_per_q)))
        events.append((max(0, int(tick)), 1, b"\xFF\x51\x03" + struct.pack(">I", us)[1:]))

    for tick, num, den in timesigs:
        d = max(1, int(den))
        dd = int(round(math.log2(d))) if (d & (d - 1)) == 0 else 2
        events.append((max(0, int(tick)), 2, bytes([0xFF, 0x58, 0x04, max(1, min(32, int(num))), max(0, min(6, dd)), 24, 8])))

    if key_sig is not None:
        sf, mi = int(key_sig[0]), 1 if key_sig[1] else 0
        sf_u8 = sf & 0xFF
        events.append((0, 3, bytes([0xFF, 0x59, 0x02, sf_u8, mi])))

    return _finalize_mtrk(events)


def _finalize_mtrk(events: List[Tuple[int, int, bytes]]) -> bytes:
    events.sort(key=lambda x: (x[0], x[1]))
    body = bytearray()
    prev_tick = 0
    for tick, _ord, payload in events:
        delta = max(0, tick - prev_tick)
        prev_tick = tick
        body.extend(_encode_vlq(delta))
        body.extend(payload)
    body.extend(b"\x00\xFF\x2F\x00")
    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def _encode_note_track(
    trk: TrackInfo,
    trk_events: List[MidiEvent],
    sec_to_tick,
    gain: float = 1.0,
    program_override: Optional[int] = None,
) -> Tuple[bytes, int]:
    """Encode a single ParsedMidi track to an MTrk chunk. Returns (mtrk_bytes, note_count)."""
    ch = trk.channel & 0x0F
    is_drum = ch == 9
    eff_prog = trk.program
    if not is_drum and program_override is not None and 0 <= int(program_override) <= 127:
        eff_prog = int(program_override)

    disp_name = trk.name
    if not is_drum and program_override is not None and 0 <= eff_prog < len(GM_INSTRUMENTS):
        disp_name = GM_INSTRUMENTS[eff_prog]

    raw: List[Tuple[int, int, bytes]] = []
    name_bytes = disp_name.encode("utf-8", errors="replace")[:255]
    raw.append((0, 0, b"\xFF\x03" + _encode_vlq(len(name_bytes)) + name_bytes))
    if not is_drum:
        raw.append((0, 1, bytes([0xC0 | ch, eff_prog & 0x7F])))

    has_prog_seen = False
    has_cc7_seen = False
    note_count = 0
    g = max(0.0, min(2.0, float(gain)))

    # Inspect original CC7 volume (default 100) so gains encode clean CC7 + residual velocity
    orig_cc7 = [int(ev.d2) & 0x7F for ev in trk_events if (ev.status & 0xF0) == 0xB0 and ev.d1 == 7]
    base_cc7 = int(orig_cc7[0]) if orig_cc7 else 100
    eff_cc7 = base_cc7
    vel_scale = 1.0
    emit_scaled_cc7 = abs(g - 1.0) > 1e-3 and g > 0.005
    if emit_scaled_cc7:
        eff_cc7 = max(1, min(127, int(round(float(base_cc7) * math.sqrt(g)))))
        ratio = eff_cc7 / float(max(1, base_cc7))
        achieved = ratio * ratio
        if g > achieved * 1.01:
            vel_scale = g / max(0.01, achieved)
        raw.append((0, 1, bytes([0xB0 | ch, 7, eff_cc7])))

    for ev in trk_events:
        st = ev.status & 0xF0
        ev_ch = ev.status & 0x0F
        tick = sec_to_tick(ev.time_sec)
        if st == 0xC0:
            if not is_drum:
                prog_val = eff_prog if (program_override is not None and 0 <= eff_prog <= 127) else (ev.d1 & 0x7F)
                if not has_prog_seen:
                    has_prog_seen = True
                    continue  # already emitted at tick 0
                raw.append((tick, 2, bytes([0xC0 | ev_ch, prog_val & 0x7F])))
        elif st == 0xD0:
            raw.append((tick, 3, bytes([0xD0 | ev_ch, ev.d1 & 0x7F])))
        elif st == 0x90 and (ev.d2 & 0x7F) > 0:
            if g <= 0.005:
                continue
            scaled = int(round((ev.d2 & 0x7F) * vel_scale))
            vel = max(1, min(127, scaled))
            note_count += 1
            raw.append((tick, 4, bytes([0x90 | ev_ch, ev.d1 & 0x7F, vel])))
        elif st == 0x80 or (st == 0x90 and (ev.d2 & 0x7F) == 0):
            if g <= 0.005:
                continue
            raw.append((tick, 1, bytes([0x80 | ev_ch, ev.d1 & 0x7F, 0])))
        elif st in (0xB0, 0xE0, 0xA0):
            if st == 0xB0 and ev.d1 == 7 and emit_scaled_cc7:
                if not has_cc7_seen and tick == 0:
                    has_cc7_seen = True
                    continue
                scaled_c7 = max(1, min(127, int(round((ev.d2 & 0x7F) * math.sqrt(g)))))
                raw.append((tick, 2, bytes([st | ev_ch, 7, scaled_c7])))
            else:
                raw.append((tick, 2, bytes([st | ev_ch, ev.d1 & 0x7F, ev.d2 & 0x7F])))

    return _finalize_mtrk(raw), note_count


def _write_smf1(out_path: str, ppq: int, tracks_bytes: List[bytes]) -> None:
    hdr = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks_bytes), ppq)
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr)
        for tb in tracks_bytes:
            f.write(tb)


def export_single_track_midi(
    parsed: ParsedMidi,
    track_idx: int,
    out_path: str,
    gain: float = 1.0,
    program_override: Optional[int] = None,
) -> int:
    """Export one separated track from ParsedMidi to its own SMF Format 1 .mid file."""
    trk = next((t for t in parsed.tracks if t.index == track_idx), None)
    if trk is None:
        raise ValueError(f"Track {track_idx} not found in {parsed.title}")

    ppq, tempos, timesigs = _build_tempo_converter(parsed)
    sec_to_tick = _build_sec_to_tick_fn(ppq, tempos)
    trk_events = [e for e in parsed.events if e.track == track_idx]

    meta = _encode_meta_track(f"{parsed.title} - {trk.name}", tempos, timesigs, parsed.key_sig)
    mtrk, n_cnt = _encode_note_track(trk, trk_events, sec_to_tick, gain=gain, program_override=program_override)
    _write_smf1(out_path, ppq, [meta, mtrk])
    return n_cnt


def export_all_tracks_midi(
    parsed: ParsedMidi,
    out_dir: str,
    track_gains: Optional[Dict[int, float]] = None,
    track_programs: Optional[Dict[int, int]] = None,
) -> List[str]:
    """Export every separated instrument track as its own numbered .mid file for FL Studio / DAW."""
    os.makedirs(out_dir, exist_ok=True)
    gains = track_gains or {}
    progs = track_programs or {}

    created: List[str] = []
    used_names: Set[str] = set()
    for pos, trk in enumerate(parsed.tracks, start=1):
        gain = gains.get(trk.index, 1.0)
        ov_prog = progs.get(trk.index)
        inst_label = trk.name
        if trk.channel != 9 and ov_prog is not None and 0 <= ov_prog < len(GM_INSTRUMENTS):
            inst_label = GM_INSTRUMENTS[ov_prog]
        base = _sanitize_filename(f"{pos:02d}_{inst_label}")
        cand = base
        suffix = 2
        while cand.lower() in used_names:
            cand = f"{base}_{suffix}"
            suffix += 1
        used_names.add(cand.lower())
        out_path = os.path.join(out_dir, f"{cand}.mid")
        export_single_track_midi(
            parsed,
            trk.index,
            out_path,
            gain=gain,
            program_override=ov_prog,
        )
        created.append(out_path)
    return created


def export_full_mix_midi(
    parsed: ParsedMidi,
    out_path: str,
    muted_tracks: Optional[Set[int]] = None,
    solo_tracks: Optional[Set[int]] = None,
    track_gains: Optional[Dict[int, float]] = None,
    track_programs: Optional[Dict[int, int]] = None,
) -> int:
    """Export all active tracks (applying Mute/Solo, Volume gains & GM overrides) as a Format 1 MIDI."""
    muted = muted_tracks or set()
    solo = solo_tracks or set()
    gains = track_gains or {}
    progs = track_programs or {}

    ppq, tempos, timesigs = _build_tempo_converter(parsed)
    sec_to_tick = _build_sec_to_tick_fn(ppq, tempos)

    tracks_bytes: List[bytes] = [_encode_meta_track(parsed.title, tempos, timesigs, parsed.key_sig)]
    total_notes = 0

    by_trk: Dict[int, List[MidiEvent]] = {}
    for ev in parsed.events:
        by_trk.setdefault(ev.track, []).append(ev)

    for trk in parsed.tracks:
        if trk.index in muted:
            continue
        if solo and trk.index not in solo:
            continue
        g = gains.get(trk.index, 1.0)
        if g <= 0.005:
            continue
        ov_prog = progs.get(trk.index)
        mtrk, n_cnt = _encode_note_track(
            trk,
            by_trk.get(trk.index, []),
            sec_to_tick,
            gain=g,
            program_override=ov_prog,
        )
        if n_cnt > 0:
            tracks_bytes.append(mtrk)
            total_notes += n_cnt

    _write_smf1(out_path, ppq, tracks_bytes)
    return total_notes

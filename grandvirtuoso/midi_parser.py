"""Pure-Python Standard MIDI File (SMF 0/1/2) parser with exact tempo-map timing."""

from __future__ import annotations

import os
import struct
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

TRACK_COLORS = [
    "#F5B942",  # Warm Concert Gold
    "#4AA8FF",  # Sapphire Blue
    "#3DDC97",  # Emerald
    "#B388FF",  # Soft Violet
    "#FF7A7A",  # Coral
    "#FFA94D",  # Amber
    "#4DD0E1",  # Cyan
    "#F48FB1",  # Rose
    "#8CE99A",  # Mint Lime
    "#748FFC",  # Sky Indigo
    "#FF922B",  # Tangerine
    "#E599F7",  # Magenta Orchid
    "#38D9A9",  # Seafoam Teal
    "#FFD43B",  # Saffron Yellow
    "#9775FA",  # Electric Lavender
    "#FF6B6B",  # Crimson Peach
]

GM_INSTRUMENTS = [
    "Acoustic Grand Piano", "Bright Acoustic Piano", "Electric Grand Piano", "Honky-tonk Piano",
    "Electric Piano 1", "Electric Piano 2", "Harpsichord", "Clavinet",
    "Celesta", "Glockenspiel", "Music Box", "Vibraphone",
    "Marimba (Đàn T'rưng)", "Xylophone", "Tubular Bells", "Dulcimer (Đàn Tam Thập Lục)",
    "Drawbar Organ", "Percussive Organ", "Rock Organ", "Church Organ",
    "Reed Organ", "Accordion", "Harmonica", "Tango Accordion",
    "Acoustic Guitar (Nylon)", "Acoustic Guitar (Steel)", "Electric Guitar (Jazz)", "Electric Guitar (Clean)",
    "Electric Guitar (Muted)", "Overdriven Guitar", "Distortion Guitar", "Guitar Harmonics",
    "Acoustic Bass", "Electric Bass (Finger)", "Electric Bass (Pick)", "Fretless Bass",
    "Slap Bass 1", "Slap Bass 2", "Synth Bass 1", "Synth Bass 2",
    "Violin", "Viola", "Cello", "Contrabass",
    "Tremolo Strings", "Pizzicato Strings", "Orchestral Harp", "Timpani",
    "String Ensemble 1", "String Ensemble 2", "Synth Strings 1", "Synth Strings 2",
    "Choir Aahs", "Voice Oohs", "Synth Choir", "Orchestra Hit",
    "Trumpet", "Trombone", "Tuba", "Muted Trumpet",
    "French Horn", "Brass Section", "Synth Brass 1", "Synth Brass 2",
    "Soprano Sax", "Alto Sax", "Tenor Sax", "Baritone Sax",
    "Oboe", "English Horn", "Bassoon", "Clarinet",
    "Piccolo", "Flute", "Recorder", "Pan Flute",
    "Blown Bottle", "Shakuhachi (Sáo Trúc)", "Whistle", "Ocarina",
    "Lead 1 (Square)", "Lead 2 (Sawtooth)", "Lead 3 (Calliope)", "Lead 4 (Chiff)",
    "Lead 5 (Charang)", "Lead 6 (Voice)", "Lead 7 (Fifths)", "Lead 8 (Bass + Lead)",
    "Pad 1 (New Age)", "Pad 2 (Warm)", "Pad 3 (Polysynth)", "Pad 4 (Choir)",
    "Pad 5 (Bowed)", "Pad 6 (Metallic)", "Pad 7 (Halo)", "Pad 8 (Sweep)",
    "FX 1 (Rain)", "FX 2 (Soundtrack)", "FX 3 (Crystal)", "FX 4 (Atmosphere)",
    "FX 5 (Brightness)", "FX 6 (Goblins)", "FX 7 (Echoes)", "FX 8 (Sci-Fi)",
    "Sitar (Đàn Bầu)", "Banjo", "Shamisen (Đàn Nguyệt / Tỳ Bà)", "Koto (Đàn Tranh)",
    "Kalimba", "Bagpipe", "Fiddle (Đàn Nhị)", "Shanai",
    "Tinkle Bell", "Agogo", "Steel Drums", "Woodblock",
    "Taiko Drum", "Melodic Tom", "Synth Drum", "Reverse Cymbal",
    "Guitar Fret Noise", "Breath Noise", "Seashore", "Bird Tweet",
    "Telephone Ring", "Helicopter", "Applause", "Gunshot",
]


@dataclass(slots=True)
class MidiNote:
    start: float
    end: float
    pitch: int
    velocity: int
    track: int
    channel: int


@dataclass(slots=True)
class MidiEvent:
    time_sec: float
    track: int
    status: int
    d1: int
    d2: int


@dataclass
class TrackInfo:
    index: int
    name: str
    channel: int
    program: int
    instrument_name: str
    note_count: int
    color_hex: str


@dataclass
class ParsedMidi:
    filepath: str
    title: str
    duration_sec: float
    ppq: int
    initial_bpm: float
    time_sig: Tuple[int, int]
    events: List[MidiEvent]
    notes: List[MidiNote]
    bar_times: List[Tuple[float, bool]]
    tracks: List[TrackInfo]
    has_explicit_time_sig: bool = False
    key_sig: Optional[Tuple[int, int]] = None
    tempo_events: List[Tuple[int, int]] = field(default_factory=list)
    timesig_events: List[Tuple[int, int, int]] = field(default_factory=list)


def _decode_text(raw: bytes) -> str:
    raw = raw.strip(b"\x00 \t\r\n")
    if not raw:
        return ""
    for enc in ("utf-8", "cp932", "cp949", "latin-1"):
        try:
            return raw.decode(enc).strip()
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace").strip()


def _read_vlq(data: bytes, pos: int, end: int) -> Tuple[int, int]:
    val = 0
    for _ in range(4):
        if pos >= end:
            return val, pos
        b = data[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            break
    return val, pos


def parse_midi(filepath: str) -> ParsedMidi:
    with open(filepath, "rb") as f:
        data = f.read()

    if len(data) < 14 or data[:4] != b"MThd":
        raise ValueError(f"Not a valid MIDI file: {filepath}")

    hdr_len = struct.unpack(">I", data[4:8])[0]
    fmt, ntrks, division = struct.unpack(">HHH", data[8:14])
    pos = 8 + hdr_len

    is_smpte = bool(division & 0x8000)
    if is_smpte:
        smpte_fps = 256 - ((division >> 8) & 0xFF)
        if smpte_fps == 29:
            smpte_fps = 29.97
        ticks_per_frame = division & 0xFF
        ppq = max(1, int(round(smpte_fps * ticks_per_frame / 2.0)))
        smpte_us_per_tick = 1_000_000.0 / max(1.0, smpte_fps * ticks_per_frame)
    else:
        ppq = max(1, division)
        smpte_us_per_tick = 0.0

    # Raw parsed events per track: (tick, order_idx, track_idx, status, d1, d2)
    raw_events: List[Tuple[int, int, int, int, int, int]] = []
    tempo_events: List[Tuple[int, int]] = [(0, 500_000)]  # default 120 BPM
    timesig_events: List[Tuple[int, int, int]] = [(0, 4, 4)]
    has_explicit_time_sig = False
    keysig_events: List[Tuple[int, int, int]] = []
    track_names: Dict[int, str] = {}
    track_programs: Dict[int, int] = {}
    track_channels: Dict[int, int] = {}
    max_tick = 0
    seq_order = 0

    for trk_idx in range(ntrks):
        # Locate next MTrk chunk (tolerate non-MTrk chunks)
        while pos + 8 <= len(data) and data[pos : pos + 4] != b"MTrk":
            chunk_len = struct.unpack(">I", data[pos + 4 : pos + 8])[0]
            pos += 8 + chunk_len
        if pos + 8 > len(data):
            break

        trk_len = struct.unpack(">I", data[pos + 4 : pos + 8])[0]
        trk_start = pos + 8
        trk_end = min(len(data), trk_start + trk_len)
        pos = trk_end

        tpos = trk_start
        tick = 0
        running_status = 0

        while tpos < trk_end:
            delta, tpos = _read_vlq(data, tpos, trk_end)
            tick += delta
            if tick > max_tick:
                max_tick = tick
            if tpos >= trk_end:
                break

            b = data[tpos]
            if b < 0x80:
                if running_status == 0:
                    break
                status = running_status
            else:
                status = b
                tpos += 1
                if status < 0xF0:
                    running_status = status

            if status == 0xFF:
                if tpos >= trk_end:
                    break
                meta_type = data[tpos]
                tpos += 1
                mlen, tpos = _read_vlq(data, tpos, trk_end)
                mdata = data[tpos : min(trk_end, tpos + mlen)]
                tpos = min(trk_end, tpos + mlen)

                if meta_type == 0x51 and len(mdata) == 3:
                    us_per_q = (mdata[0] << 16) | (mdata[1] << 8) | mdata[2]
                    if us_per_q > 0:
                        tempo_events.append((tick, us_per_q))
                elif meta_type == 0x58 and len(mdata) >= 2:
                    num = max(1, mdata[0])
                    den = 1 << min(6, mdata[1])
                    timesig_events.append((tick, num, den))
                    has_explicit_time_sig = True
                elif meta_type == 0x59 and len(mdata) >= 2:
                    sf_raw = mdata[0]
                    sf = (sf_raw - 256) if sf_raw >= 128 else sf_raw
                    if -7 <= sf <= 7:
                        keysig_events.append((tick, sf, 1 if mdata[1] else 0))
                elif meta_type in (0x03, 0x04) and trk_idx not in track_names:
                    txt = _decode_text(mdata)
                    if txt:
                        track_names[trk_idx] = txt
                elif meta_type == 0x2F:
                    break
            elif status in (0xF0, 0xF7):
                slen, tpos = _read_vlq(data, tpos, trk_end)
                tpos = min(trk_end, tpos + slen)
            elif status >= 0xF1:
                if status in (0xF1, 0xF3):
                    tpos = min(trk_end, tpos + 1)
                elif status == 0xF2:
                    tpos = min(trk_end, tpos + 2)
            else:
                msg_type = status & 0xF0
                ch = status & 0x0F
                if msg_type in (0xC0, 0xD0):
                    if tpos >= trk_end:
                        break
                    d1 = data[tpos] & 0x7F
                    tpos += 1
                    d2 = 0
                    if msg_type == 0xC0:
                        track_programs.setdefault(trk_idx, d1)
                        track_channels.setdefault(trk_idx, ch)
                else:
                    if tpos + 1 >= trk_end:
                        break
                    d1 = data[tpos] & 0x7F
                    d2 = data[tpos + 1] & 0x7F
                    tpos += 2
                    if msg_type == 0x90 and d2 > 0:
                        track_channels.setdefault(trk_idx, ch)

                raw_events.append((tick, seq_order, trk_idx, status, d1, d2))
                seq_order += 1

    # Deduplicate tempo events at identical tick (keep latest)
    tempo_map_dict: Dict[int, int] = {}
    for t_tick, us in tempo_events:
        tempo_map_dict[t_tick] = us
    tempo_points = sorted(tempo_map_dict.items(), key=lambda x: x[0])

    # Precompute cumulative seconds at each tempo change point
    tempo_segments: List[Tuple[int, float, float]] = []  # (tick, sec_at_tick, sec_per_tick)
    cur_tick = 0
    cur_sec = 0.0
    cur_us = tempo_points[0][1]
    for t_tick, us in tempo_points:
        sec_per_tick = (smpte_us_per_tick / 1_000_000.0) if is_smpte else (cur_us / 1_000_000.0 / ppq)
        cur_sec += (t_tick - cur_tick) * sec_per_tick
        cur_tick = t_tick
        cur_us = us
        new_spt = (smpte_us_per_tick / 1_000_000.0) if is_smpte else (cur_us / 1_000_000.0 / ppq)
        tempo_segments.append((t_tick, cur_sec, new_spt))

    import bisect
    seg_ticks = [s[0] for s in tempo_segments]

    def tick_to_sec(t: int) -> float:
        idx = bisect.bisect_right(seg_ticks, t) - 1
        if idx < 0:
            idx = 0
        seg_t, seg_s, spt = tempo_segments[idx]
        return seg_s + (t - seg_t) * spt

    # Sort all MIDI events by (tick, order)
    # In Format 0/1, put program/bank/CC slightly before note-ons at the exact same tick
    def ev_priority(ev_tuple: Tuple[int, int, int, int, int, int]) -> Tuple[int, int, int]:
        tick, order, _, status, _, d2 = ev_tuple
        st = status & 0xF0
        if st == 0x80 or (st == 0x90 and d2 == 0):
            p = 0
        elif st in (0xC0, 0xB0, 0xE0):
            p = 1
        else:
            p = 2
        return (tick, p, order)

    raw_events.sort(key=ev_priority)

    events: List[MidiEvent] = []
    open_notes: Dict[Tuple[int, int, int], deque] = defaultdict(deque)
    notes: List[MidiNote] = []
    track_note_counts: Dict[int, int] = defaultdict(int)

    last_event_sec = 0.0
    for tick, _, trk_idx, status, d1, d2 in raw_events:
        t_sec = tick_to_sec(tick)
        if t_sec > last_event_sec:
            last_event_sec = t_sec
        events.append(MidiEvent(t_sec, trk_idx, status, d1, d2))

        st = status & 0xF0
        ch = status & 0x0F
        if st == 0x90 and d2 > 0:
            open_notes[(trk_idx, ch, d1)].append((t_sec, d2))
            track_note_counts[trk_idx] += 1
        elif st == 0x80 or (st == 0x90 and d2 == 0):
            q = open_notes.get((trk_idx, ch, d1))
            if q:
                start_t, vel = q.popleft()
                end_t = max(start_t + 0.02, t_sec)
                notes.append(MidiNote(start_t, end_t, d1, vel, trk_idx, ch))

    duration_sec = max(last_event_sec, tick_to_sec(max_tick))
    for (trk_idx, ch, pitch), q in open_notes.items():
        while q:
            start_t, vel = q.popleft()
            end_t = max(start_t + 0.05, duration_sec)
            notes.append(MidiNote(start_t, end_t, pitch, vel, trk_idx, ch))

    notes.sort(key=lambda n: (n.start, n.pitch))
    if notes:
        duration_sec = max(duration_sec, max(n.end for n in notes))

    # Build measure/beat grid
    ts_dict: Dict[int, Tuple[int, int]] = {}
    for t_tick, num, den in timesig_events:
        ts_dict[t_tick] = (num, den)
    ts_points = sorted(ts_dict.items(), key=lambda x: x[0])

    bar_times: List[Tuple[float, bool]] = []
    if max_tick > 0 and ppq > 0:
        cur_t = 0
        ts_idx = 0
        cur_num, cur_den = ts_points[0][1]
        beat_ticks = max(1, int(round(ppq * (4.0 / cur_den))))
        beat_in_bar = 0
        max_grid_ticks = max_tick + ppq * 4
        # Guard against insanely long/corrupt files
        steps = 0
        while cur_t <= max_grid_ticks and steps < 30000:
            while ts_idx + 1 < len(ts_points) and cur_t >= ts_points[ts_idx + 1][0]:
                ts_idx += 1
                cur_num, cur_den = ts_points[ts_idx][1]
                beat_ticks = max(1, int(round(ppq * (4.0 / cur_den))))
                beat_in_bar = 0
            bar_times.append((tick_to_sec(cur_t), beat_in_bar == 0))
            beat_in_bar = (beat_in_bar + 1) % max(1, cur_num)
            cur_t += beat_ticks
            steps += 1

    # Build TrackInfo for note-bearing tracks
    tracks: List[TrackInfo] = []
    color_idx = 0
    for trk_idx in sorted(track_note_counts.keys()):
        cnt = track_note_counts[trk_idx]
        if cnt <= 0:
            continue
        ch = track_channels.get(trk_idx, 0)
        prog = track_programs.get(trk_idx, 0)
        if ch == 9:
            inst_name = "Percussion / Drums"
        elif 0 <= prog < len(GM_INSTRUMENTS):
            inst_name = GM_INSTRUMENTS[prog]
        else:
            inst_name = f"Program {prog}"
        name = track_names.get(trk_idx) or (f"Track {trk_idx + 1}" if ntrks > 1 else "Piano")
        color = TRACK_COLORS[color_idx % len(TRACK_COLORS)]
        color_idx += 1
        tracks.append(TrackInfo(trk_idx, name, ch, prog, inst_name, cnt, color))

    # Pick initial BPM (prefer first tempo with notes or first tempo in file)
    initial_bpm = 60_000_000.0 / max(1, tempo_points[0][1])
    if len(tempo_points) > 1 and tempo_points[0][0] == 0 and tempo_points[1][0] <= ppq:
        initial_bpm = 60_000_000.0 / max(1, tempo_points[1][1])

    first_ts = ts_points[0][1]
    first_ks: Optional[Tuple[int, int]] = None
    if keysig_events:
        keysig_events.sort(key=lambda x: x[0])
        first_ks = (keysig_events[0][1], keysig_events[0][2])
    base_title = os.path.splitext(os.path.basename(filepath))[0].replace("_", " ")

    return ParsedMidi(
        filepath=filepath,
        title=base_title,
        duration_sec=duration_sec,
        ppq=ppq,
        initial_bpm=round(initial_bpm, 1),
        time_sig=first_ts,
        events=events,
        notes=notes,
        bar_times=bar_times,
        tracks=tracks,
        has_explicit_time_sig=has_explicit_time_sig,
        key_sig=first_ks,
        tempo_events=tempo_points,
        timesig_events=[(t, n, d) for t, (n, d) in ts_points],
    )

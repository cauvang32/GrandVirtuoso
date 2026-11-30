"""60fps Cairo Falling-Notes Waterfall + Interactive 88-Key Grand Piano & Stereo VU Meter."""

from __future__ import annotations

import bisect
import math
from typing import Callable, Dict, List, Optional, Tuple

import cairo
import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gdk, Gtk  # noqa: E402

from .midi_parser import MidiNote, TRACK_COLORS, TrackInfo  # noqa: E402

MIN_MIDI_PITCH = 21  # A0
MAX_MIDI_PITCH = 108  # C8
BLACK_PCS = {1, 3, 6, 8, 10}


def _hex_to_rgb(hex_color: str) -> Tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return (
        int(h[0:2], 16) / 255.0,
        int(h[2:4], 16) / 255.0,
        int(h[4:6], 16) / 255.0,
    )


def _rounded_rect(cr: cairo.Context, x: float, y: float, w: float, h: float, r: float) -> None:
    r = min(r, w * 0.5, h * 0.5)
    if r <= 0.5:
        cr.rectangle(x, y, w, h)
        return
    cr.new_sub_path()
    cr.arc(x + w - r, y + r, r, -math.pi * 0.5, 0.0)
    cr.arc(x + w - r, y + h - r, r, 0.0, math.pi * 0.5)
    cr.arc(x + r, y + h - r, r, math.pi * 0.5, math.pi)
    cr.arc(x + r, y + r, r, math.pi, math.pi * 1.5)
    cr.close_path()


class PianoVisualizer(Gtk.DrawingArea):
    """High-FPS Cairo Synthesia-style falling notes + interactive 88-key keyboard."""

    def __init__(
        self,
        on_note_on: Optional[Callable[[int, int], None]] = None,
        on_note_off: Optional[Callable[[int], None]] = None,
    ) -> None:
        super().__init__()
        self.set_hexpand(True)
        self.set_vexpand(True)
        self.set_content_height(360)
        self.set_draw_func(self._on_draw)

        self._on_note_on = on_note_on
        self._on_note_off = on_note_off

        self._notes: List[MidiNote] = []
        self._note_starts: List[float] = []
        self._max_note_dur: float = 4.0
        self._bar_times: List[Tuple[float, bool]] = []
        self._bar_secs: List[float] = []
        self._track_colors: Dict[int, Tuple[float, float, float]] = {}
        self._muted_tracks: set[int] = set()
        self._solo_tracks: set[int] = set()

        self._current_time: float = 0.0
        self._lookahead_sec: float = 3.1
        self._sustain_down: bool = False
        self._active_keys: List[int] = [0] * 128
        self._key_tracks: List[int] = [-1] * 128

        # Cached keyboard geometry
        self._cached_w: int = -1
        self._white_rects: List[Tuple[int, float, float]] = []  # (pitch, x, w)
        self._black_rects: List[Tuple[int, float, float]] = []  # (pitch, x, w)
        self._pitch_lanes: Dict[int, Tuple[float, float, bool]] = {}  # pitch -> (x, w, is_black)

        # Mouse audition state
        self._pointer_down: bool = False
        self._mouse_pitch: Optional[int] = None

        click = Gtk.GestureClick()
        click.connect("pressed", self._on_pressed)
        click.connect("released", self._on_released)
        click.connect("cancel", self._on_cancel)
        self.add_controller(click)

        motion = Gtk.EventControllerMotion()
        motion.connect("motion", self._on_motion)
        motion.connect("leave", self._on_leave)
        self.add_controller(motion)

    def set_midi_data(
        self,
        notes: List[MidiNote],
        bar_times: List[Tuple[float, bool]],
        tracks: List[TrackInfo],
    ) -> None:
        self._notes = notes
        self._note_starts = [n.start for n in notes]
        self._max_note_dur = max((n.end - n.start for n in notes), default=4.0)
        self._max_note_dur = min(max(self._max_note_dur, 2.0), 30.0)
        self._bar_times = bar_times
        self._bar_secs = [b[0] for b in bar_times]
        self._track_colors = {t.index: _hex_to_rgb(t.color_hex) for t in tracks}
        self._muted_tracks.clear()
        self._solo_tracks.clear()
        self.queue_draw()

    def set_track_states(self, muted: set[int], soloed: set[int]) -> None:
        self._muted_tracks = set(muted)
        self._solo_tracks = set(soloed)
        self.queue_draw()

    def update_playback_state(
        self,
        current_time: float,
        sustain_down: bool,
        active_keys: List[int],
        key_tracks: List[int],
    ) -> None:
        self._current_time = current_time
        self._sustain_down = sustain_down
        self._active_keys = active_keys
        self._key_tracks = key_tracks
        self.queue_draw()

    def _ensure_layout(self, width: int) -> None:
        if width == self._cached_w and self._pitch_lanes:
            return
        self._cached_w = width
        self._white_rects.clear()
        self._black_rects.clear()
        self._pitch_lanes.clear()

        white_pitches = [p for p in range(MIN_MIDI_PITCH, MAX_MIDI_PITCH + 1) if (p % 12) not in BLACK_PCS]
        num_white = len(white_pitches)  # 52
        ww = width / float(num_white)
        bw = ww * 0.62

        white_idx_by_pitch: Dict[int, int] = {}
        for idx, p in enumerate(white_pitches):
            x = idx * ww
            self._white_rects.append((p, x, ww))
            self._pitch_lanes[p] = (x, ww, False)
            white_idx_by_pitch[p] = idx

        # Slight optical offsets for realistic piano black key placement
        black_offsets = {1: -0.05, 3: 0.05, 6: -0.06, 8: 0.0, 10: 0.06}
        for p in range(MIN_MIDI_PITCH, MAX_MIDI_PITCH + 1):
            pc = p % 12
            if pc in BLACK_PCS:
                left_white_idx = white_idx_by_pitch.get(p - 1, 0)
                center_x = (left_white_idx + 1) * ww + black_offsets.get(pc, 0.0) * ww
                bx = center_x - bw * 0.5
                self._black_rects.append((p, bx, bw))
                self._pitch_lanes[p] = (bx, bw, True)

    def _hit_test_key(self, x: float, y: float) -> Optional[int]:
        w = self.get_width()
        h = self.get_height()
        if w <= 0 or h <= 0:
            return None
        self._ensure_layout(w)
        kb_h = max(88.0, min(148.0, h * 0.25))
        hit_y = h - kb_h
        if y < hit_y:
            return None

        # Check black keys first since they sit on top of white keys
        black_h = kb_h * 0.63
        if y <= hit_y + black_h:
            for p, bx, bw in self._black_rects:
                if bx <= x <= bx + bw:
                    return p

        for p, wx, ww in self._white_rects:
            if wx <= x <= wx + ww:
                return p
        return None

    def _calc_velocity(self, y: float) -> int:
        h = self.get_height()
        kb_h = max(88.0, min(148.0, h * 0.25))
        hit_y = h - kb_h
        rel = max(0.0, min(1.0, (y - hit_y) / max(1.0, kb_h)))
        return int(60 + rel * 58)

    def _on_pressed(self, _gesture: Gtk.GestureClick, _n: int, x: float, y: float) -> None:
        self._pointer_down = True
        p = self._hit_test_key(x, y)
        if p is not None:
            self._mouse_pitch = p
            if self._on_note_on:
                self._on_note_on(p, self._calc_velocity(y))

    def _on_motion(self, _ctrl: Gtk.EventControllerMotion, x: float, y: float) -> None:
        if not self._pointer_down:
            return
        p = self._hit_test_key(x, y)
        if p != self._mouse_pitch:
            if self._mouse_pitch is not None and self._on_note_off:
                self._on_note_off(self._mouse_pitch)
            self._mouse_pitch = p
            if p is not None and self._on_note_on:
                self._on_note_on(p, self._calc_velocity(y))

    def _release_mouse_note(self) -> None:
        self._pointer_down = False
        if self._mouse_pitch is not None:
            if self._on_note_off:
                self._on_note_off(self._mouse_pitch)
            self._mouse_pitch = None

    def _on_released(self, *_args) -> None:
        self._release_mouse_note()

    def _on_cancel(self, *_args) -> None:
        self._release_mouse_note()

    def _on_leave(self, *_args) -> None:
        if self._pointer_down:
            self._release_mouse_note()

    def _color_for_track(self, track_idx: int) -> Tuple[float, float, float]:
        if track_idx in self._track_colors:
            return self._track_colors[track_idx]
        return _hex_to_rgb(TRACK_COLORS[max(0, track_idx) % len(TRACK_COLORS)])

    def _on_draw(self, _area: Gtk.DrawingArea, cr: cairo.Context, width: int, height: int) -> None:
        if width <= 4 or height <= 4:
            return
        self._ensure_layout(width)

        kb_h = max(88.0, min(148.0, height * 0.25))
        hit_y = height - kb_h
        t_now = self._current_time
        t_top = t_now + self._lookahead_sec
        px_per_sec = hit_y / self._lookahead_sec

        # 1. Background gradient for falling-note stage
        bg = cairo.LinearGradient(0, 0, 0, hit_y)
        bg.add_color_stop_rgb(0.0, 0.032, 0.038, 0.058)
        bg.add_color_stop_rgb(0.75, 0.045, 0.054, 0.082)
        bg.add_color_stop_rgb(1.0, 0.062, 0.072, 0.105)
        cr.set_source(bg)
        cr.rectangle(0, 0, width, hit_y)
        cr.fill()

        # 2. Subtle black-key lane columns & octave C lines
        for p in range(MIN_MIDI_PITCH, MAX_MIDI_PITCH + 1):
            lx, lw, is_blk = self._pitch_lanes[p]
            if is_blk:
                cr.set_source_rgba(0.0, 0.0, 0.0, 0.28)
                cr.rectangle(lx, 0, lw, hit_y)
                cr.fill()
            elif p % 12 == 0:
                cr.set_source_rgba(1.0, 1.0, 1.0, 0.055)
                cr.set_line_width(1.0)
                cr.move_to(lx, 0)
                cr.line_to(lx, hit_y)
                cr.stroke()

        # 3. Measure & Beat grid lines
        if self._bar_secs:
            b_lo = bisect.bisect_left(self._bar_secs, t_now - 0.1)
            b_hi = bisect.bisect_right(self._bar_secs, t_top)
            for idx in range(b_lo, b_hi):
                bt, is_bar = self._bar_times[idx]
                by = hit_y - (bt - t_now) * px_per_sec
                if 0 <= by <= hit_y:
                    if is_bar:
                        cr.set_source_rgba(1.0, 1.0, 1.0, 0.11)
                        cr.set_line_width(1.1)
                    else:
                        cr.set_source_rgba(1.0, 1.0, 1.0, 0.035)
                        cr.set_line_width(0.8)
                    cr.move_to(0, by)
                    cr.line_to(width, by)
                    cr.stroke()

        # 4. Falling notes (O(visible) via binary search)
        if self._notes:
            hi = bisect.bisect_right(self._note_starts, t_top)
            lo = bisect.bisect_left(self._note_starts, max(0.0, t_now - self._max_note_dur - 0.2))
            for i in range(lo, hi):
                n = self._notes[i]
                if n.end < t_now - 0.03:
                    continue
                if n.pitch < MIN_MIDI_PITCH or n.pitch > MAX_MIDI_PITCH:
                    continue

                is_audible = True
                if n.track in self._muted_tracks:
                    is_audible = False
                elif self._solo_tracks and n.track not in self._solo_tracks:
                    is_audible = False

                lx, lw, is_blk = self._pitch_lanes[n.pitch]
                pad = 1.0 if is_blk else 1.4
                nx = lx + pad
                nw = max(2.0, lw - pad * 2.0)

                y_bot = hit_y - (n.start - t_now) * px_per_sec
                y_top = hit_y - (n.end - t_now) * px_per_sec
                if y_bot < 0 or y_top > hit_y:
                    continue

                cy_top = max(-4.0, y_top)
                cy_bot = min(hit_y, y_bot)
                nh = max(3.0, cy_bot - cy_top)

                r, g, b = self._color_for_track(n.track)
                vel_bright = 0.58 + 0.42 * (n.velocity / 127.0)
                if not is_audible:
                    alpha = 0.20
                else:
                    alpha = 0.92 if not is_blk else 0.96

                cr_r = min(1.0, r * vel_bright)
                cr_g = min(1.0, g * vel_bright)
                cr_b = min(1.0, b * vel_bright)

                # Active note impact glow at keyboard line
                is_active = is_audible and (n.start <= t_now <= n.end)
                if is_active:
                    glow = cairo.RadialGradient(
                        nx + nw * 0.5, hit_y, 1.0,
                        nx + nw * 0.5, hit_y, max(18.0, nw * 1.9),
                    )
                    glow.add_color_stop_rgba(0.0, min(1.0, cr_r + 0.25), min(1.0, cr_g + 0.25), min(1.0, cr_b + 0.25), 0.72)
                    glow.add_color_stop_rgba(1.0, cr_r, cr_g, cr_b, 0.0)
                    cr.set_source(glow)
                    cr.arc(nx + nw * 0.5, hit_y, max(18.0, nw * 1.9), math.pi, 2.0 * math.pi)
                    cr.fill()

                # Note bar body
                _rounded_rect(cr, nx, cy_top, nw, nh, min(4.5, nw * 0.32))
                cr.set_source_rgba(cr_r, cr_g, cr_b, alpha)
                cr.fill_preserve()

                # Crisp highlight edge
                if is_audible:
                    cr.set_source_rgba(
                        min(1.0, cr_r + 0.32),
                        min(1.0, cr_g + 0.32),
                        min(1.0, cr_b + 0.32),
                        0.65 if is_active else 0.35,
                    )
                    cr.set_line_width(1.0)
                    cr.stroke()
                else:
                    cr.new_path()

        # 5. Sustain Pedal glow ribbon along the hit-line
        if self._sustain_down:
            sus_grad = cairo.LinearGradient(0, hit_y - 16.0, 0, hit_y)
            sus_grad.add_color_stop_rgba(0.0, 0.96, 0.74, 0.28, 0.0)
            sus_grad.add_color_stop_rgba(1.0, 0.96, 0.74, 0.28, 0.30)
            cr.set_source(sus_grad)
            cr.rectangle(0, hit_y - 16.0, width, 16.0)
            cr.fill()

        # Felt red rail above keys (like a real grand piano fallboard)
        cr.set_source_rgb(0.45, 0.08, 0.10)
        cr.rectangle(0, hit_y - 2.5, width, 2.5)
        cr.fill()
        if self._sustain_down:
            cr.set_source_rgba(0.98, 0.78, 0.34, 0.85)
            cr.rectangle(0, hit_y - 2.5, width, 2.5)
            cr.fill()

        # 6. 88-Key Keyboard: White keys first
        for p, wx, ww in self._white_rects:
            vel = self._active_keys[p]
            pressed = vel > 0
            x0 = wx + 0.5
            kw = max(1.0, ww - 1.0)
            kh = kb_h - 1.0

            _rounded_rect(cr, x0, hit_y, kw, kh, 3.0)
            if pressed:
                tr, tg, tb = self._color_for_track(self._key_tracks[p])
                strength = 0.55 + 0.45 * (vel / 127.0)
                wg = cairo.LinearGradient(0, hit_y, 0, hit_y + kh)
                wg.add_color_stop_rgb(0.0, 0.72 * tr + 0.22, 0.72 * tg + 0.22, 0.72 * tb + 0.22)
                wg.add_color_stop_rgb(1.0, min(1.0, tr * strength + 0.18), min(1.0, tg * strength + 0.18), min(1.0, tb * strength + 0.18))
                cr.set_source(wg)
            else:
                wg = cairo.LinearGradient(0, hit_y, 0, hit_y + kh)
                wg.add_color_stop_rgb(0.0, 0.86, 0.87, 0.90)
                wg.add_color_stop_rgb(0.12, 0.96, 0.97, 0.98)
                wg.add_color_stop_rgb(1.0, 0.89, 0.90, 0.93)
                cr.set_source(wg)
            cr.fill_preserve()

            cr.set_source_rgb(0.16, 0.18, 0.22)
            cr.set_line_width(0.8)
            cr.stroke()

            # Label C octaves cleanly
            if p % 12 == 0 and ww >= 11.0:
                octave = (p // 12) - 1
                cr.set_source_rgba(0.15, 0.18, 0.24, 0.85 if not pressed else 0.95)
                cr.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
                cr.set_font_size(min(10.0, ww * 0.52))
                cr.move_to(x0 + 2.5, hit_y + kh - 6.0)
                cr.show_text(f"C{octave}")

        # 7. Black keys on top
        black_h = kb_h * 0.63
        for p, bx, bw in self._black_rects:
            vel = self._active_keys[p]
            pressed = vel > 0
            _rounded_rect(cr, bx, hit_y, bw, black_h, 2.5)
            if pressed:
                tr, tg, tb = self._color_for_track(self._key_tracks[p])
                bg_k = cairo.LinearGradient(0, hit_y, 0, hit_y + black_h)
                bg_k.add_color_stop_rgb(0.0, tr * 0.72, tg * 0.72, tb * 0.72)
                bg_k.add_color_stop_rgb(1.0, min(1.0, tr + 0.18), min(1.0, tg + 0.18), min(1.0, tb + 0.18))
                cr.set_source(bg_k)
            else:
                bg_k = cairo.LinearGradient(0, hit_y, 0, hit_y + black_h)
                bg_k.add_color_stop_rgb(0.0, 0.06, 0.07, 0.09)
                bg_k.add_color_stop_rgb(0.80, 0.15, 0.16, 0.20)
                bg_k.add_color_stop_rgb(1.0, 0.09, 0.10, 0.13)
                cr.set_source(bg_k)
            cr.fill_preserve()

            cr.set_source_rgb(0.02, 0.02, 0.03)
            cr.set_line_width(1.0)
            cr.stroke()

            # Subtle glossy key-top bevel
            if not pressed:
                cr.set_source_rgba(1.0, 1.0, 1.0, 0.12)
                cr.rectangle(bx + 1.5, hit_y + 2.0, max(1.0, bw - 3.0), max(2.0, black_h - 10.0))
                cr.fill()


class StereoVuMeter(Gtk.DrawingArea):
    """Sleek stereo peak & RMS meter bar for the studio info strip."""

    def __init__(self) -> None:
        super().__init__()
        self.set_content_width(136)
        self.set_content_height(16)
        self.set_draw_func(self._on_draw)
        self._peak_l = 0.0
        self._peak_r = 0.0
        self._hold_l = 0.0
        self._hold_r = 0.0

    def update_levels(self, peak_l: float, peak_r: float) -> None:
        self._peak_l = self._peak_l * 0.55 + peak_l * 0.45
        self._peak_r = self._peak_r * 0.55 + peak_r * 0.45
        self._hold_l = max(self._hold_l * 0.96, peak_l)
        self._hold_r = max(self._hold_r * 0.96, peak_r)
        self.queue_draw()

    @staticmethod
    def _lin_to_norm(x: float) -> float:
        if x <= 1e-5:
            return 0.0
        db = 20.0 * math.log10(x)
        return max(0.0, min(1.0, (db + 54.0) / 54.0))

    def _on_draw(self, _area: Gtk.DrawingArea, cr: cairo.Context, width: int, height: int) -> None:
        bar_h = max(4.0, (height - 4.0) * 0.5)
        for ch, (pk, hd, y0) in enumerate((
            (self._peak_l, self._hold_l, 1.0),
            (self._peak_r, self._hold_r, 3.0 + bar_h),
        )):
            _rounded_rect(cr, 0, y0, width, bar_h, 2.0)
            cr.set_source_rgba(1.0, 1.0, 1.0, 0.08)
            cr.fill()

            norm = self._lin_to_norm(pk)
            if norm > 0.005:
                grad = cairo.LinearGradient(0, 0, width, 0)
                grad.add_color_stop_rgb(0.0, 0.24, 0.86, 0.58)
                grad.add_color_stop_rgb(0.75, 0.96, 0.76, 0.30)
                grad.add_color_stop_rgb(0.95, 0.96, 0.32, 0.30)
                cr.set_source(grad)
                _rounded_rect(cr, 0, y0, width * norm, bar_h, 2.0)
                cr.fill()

            hnorm = self._lin_to_norm(hd)
            if hnorm > 0.02:
                hx = min(width - 2.0, width * hnorm)
                cr.set_source_rgba(1.0, 0.92, 0.72, 0.9)
                cr.rectangle(hx, y0, 1.8, bar_h)
                cr.fill()

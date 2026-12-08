"""FL Studio-style Multi-Track Instrument Lanes & Channel Rack Timeline Widget (GTK4 + Cairo)."""

from __future__ import annotations

import bisect
import math
from typing import Callable, Dict, List, Optional, Set, Tuple

import cairo
import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gdk, Gtk  # noqa: E402

from .midi_parser import GM_INSTRUMENTS, MidiNote, ParsedMidi, TrackInfo  # noqa: E402


def _hex_to_rgb(hex_color: str) -> Tuple[float, float, float]:
    hc = (hex_color or "#F5B942").lstrip("#")
    if len(hc) != 6:
        return (0.96, 0.73, 0.26)
    return (int(hc[0:2], 16) / 255.0, int(hc[2:4], 16) / 255.0, int(hc[4:6], 16) / 255.0)


def _rounded_rect(cr: cairo.Context, x: float, y: float, w: float, h: float, r: float) -> None:
    r = min(r, w * 0.5, h * 0.5)
    if r <= 0.0:
        cr.rectangle(x, y, w, h)
        return
    cr.new_sub_path()
    cr.arc(x + w - r, y + r, r, -math.pi * 0.5, 0.0)
    cr.arc(x + w - r, y + h - r, r, 0.0, math.pi * 0.5)
    cr.arc(x + r, y + h - r, r, math.pi * 0.5, math.pi)
    cr.arc(x + r, y + r, r, math.pi, math.pi * 1.5)
    cr.close_path()


class MultiTrackTimeline(Gtk.Box):
    """FL Studio-inspired multi-instrument split DAW timeline with inline M/S/Gain & mini piano roll."""

    HEADER_W = 246.0
    RULER_H = 26.0
    LANE_H = 56.0

    def __init__(
        self,
        on_seek: Optional[Callable[[float], None]] = None,
        on_toggle_mute: Optional[Callable[[int], None]] = None,
        on_toggle_solo: Optional[Callable[[int], None]] = None,
        on_set_gain: Optional[Callable[[int, float], None]] = None,
        on_select_track: Optional[Callable[[int], None]] = None,
        on_reset_mix: Optional[Callable[[], None]] = None,
        on_export_all_tracks: Optional[Callable[[], None]] = None,
        on_auto_balance: Optional[Callable[[], None]] = None,
        on_save_mixed_midi: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self.set_vexpand(True)
        self.set_hexpand(True)

        self._on_seek = on_seek
        self._on_toggle_mute = on_toggle_mute
        self._on_toggle_solo = on_toggle_solo
        self._on_set_gain = on_set_gain
        self._on_select_track = on_select_track
        self._on_reset_mix = on_reset_mix
        self._on_export_all = on_export_all_tracks
        self._on_auto_balance = on_auto_balance
        self._on_save_mixed = on_save_mixed_midi

        # Sequence data
        self._tracks: List[TrackInfo] = []
        self._notes_by_track: Dict[int, List[MidiNote]] = {}
        self._starts_by_track: Dict[int, List[float]] = {}
        self._max_dur_by_track: Dict[int, float] = {}
        self._pitch_span_by_track: Dict[int, Tuple[int, int]] = {}
        self._bar_times: List[Tuple[float, bool]] = []
        self._duration_sec: float = 0.0

        # Live track state
        self._muted_tracks: Set[int] = set()
        self._solo_tracks: Set[int] = set()
        self._track_gains: Dict[int, float] = {}
        self._track_programs: Dict[int, int] = {}
        self._selected_track: Optional[int] = None

        # Playback & viewport state
        self._current_time: float = 0.0
        self._active_track_set: Set[int] = set()
        self._px_per_sec: float = 42.0
        self._scroll_x: float = 0.0
        self._scroll_y: float = 0.0
        self._follow_playhead: bool = True
        self._syncing_adj: bool = False
        self._last_pointer_x: float = self.HEADER_W + 40.0

        # Drag interaction state
        self._drag_mode: str = ""  # "seek" | "gain"
        self._drag_track: Optional[int] = None
        self._drag_gain_x0: float = 0.0
        self._drag_gain_w: float = 1.0

        self._build_toolbar()
        self._build_canvas_grid()

    # ------------------------------------------------------------------ UI Layout
    def _build_toolbar(self) -> None:
        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        bar.add_css_class("gv-mt-toolbar")

        title = Gtk.Label(label="FL INSTRUMENT LANES")
        title.add_css_class("gv-section-label")
        bar.append(title)

        self._count_lbl = Gtk.Label(label="0 tracks")
        self._count_lbl.add_css_class("gv-stat-pill")
        bar.append(self._count_lbl)

        hint = Gtk.Label(label="Click lane to focus • Double-click to solo • Drag timeline to seek")
        hint.add_css_class("gv-song-meta")
        hint.set_margin_start(6)
        hint.set_hexpand(True)
        hint.set_halign(Gtk.Align.START)
        bar.append(hint)

        self._follow_btn = Gtk.ToggleButton(label="Follow", active=True)
        self._follow_btn.add_css_class("flat")
        self._follow_btn.set_tooltip_text("Auto-scroll timeline with playhead")
        self._follow_btn.connect("toggled", lambda b: setattr(self, "_follow_playhead", b.get_active()))
        bar.append(self._follow_btn)

        zoom_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        zoom_box.add_css_class("linked")
        z_out = Gtk.Button(label="-")
        z_out.set_tooltip_text("Zoom out timeline")
        z_out.connect("clicked", lambda _b: self._zoom_by(0.75))
        z_fit = Gtk.Button(label="Fit")
        z_fit.set_tooltip_text("Fit entire song horizontally")
        z_fit.connect("clicked", lambda _b: self.fit_to_width())
        z_in = Gtk.Button(label="+")
        z_in.set_tooltip_text("Zoom in timeline")
        z_in.connect("clicked", lambda _b: self._zoom_by(1.33))
        zoom_box.append(z_out)
        zoom_box.append(z_fit)
        zoom_box.append(z_in)
        bar.append(zoom_box)

        auto_btn = Gtk.Button(label="Auto-Balance")
        auto_btn.add_css_class("suggested-action")
        auto_btn.set_tooltip_text("Automatically balance quiet leads/guitars vs loud pads, bass & drums")
        auto_btn.connect("clicked", lambda _b: self._on_auto_balance and self._on_auto_balance())
        bar.append(auto_btn)

        save_mix_btn = Gtk.Button(label="Save Mix")
        save_mix_btn.add_css_class("flat")
        save_mix_btn.set_tooltip_text("Save customized instrument volumes & mutes into a new .mid file")
        save_mix_btn.connect("clicked", lambda _b: self._on_save_mixed and self._on_save_mixed())
        bar.append(save_mix_btn)

        reset_btn = Gtk.Button(label="Reset Mix")
        reset_btn.add_css_class("flat")
        reset_btn.set_tooltip_text("Clear Mute/Solo & reset all track volumes to 100%")
        reset_btn.connect("clicked", lambda _b: self._on_reset_mix and self._on_reset_mix())
        bar.append(reset_btn)

        export_btn = Gtk.Button(label="Split Export (FL)")
        export_btn.set_tooltip_text("Export every separated musical instrument as its own .mid file for FL Studio")
        export_btn.connect("clicked", lambda _b: self._on_export_all and self._on_export_all())
        bar.append(export_btn)

        self.append(bar)

    def _build_canvas_grid(self) -> None:
        grid = Gtk.Grid()
        grid.set_vexpand(True)
        grid.set_hexpand(True)

        self._canvas = Gtk.DrawingArea()
        self._canvas.set_hexpand(True)
        self._canvas.set_vexpand(True)
        self._canvas.set_size_request(420, 170)
        self._canvas.set_draw_func(self._on_draw)

        self._hadj = Gtk.Adjustment(value=0.0, lower=0.0, upper=100.0, step_increment=24.0, page_increment=160.0, page_size=100.0)
        self._vadj = Gtk.Adjustment(value=0.0, lower=0.0, upper=100.0, step_increment=28.0, page_increment=120.0, page_size=100.0)
        self._hadj.connect("value-changed", self._on_hscroll_changed)
        self._vadj.connect("value-changed", self._on_vscroll_changed)

        hscroll = Gtk.Scrollbar(orientation=Gtk.Orientation.HORIZONTAL, adjustment=self._hadj)
        vscroll = Gtk.Scrollbar(orientation=Gtk.Orientation.VERTICAL, adjustment=self._vadj)

        grid.attach(self._canvas, 0, 0, 1, 1)
        grid.attach(vscroll, 1, 0, 1, 1)
        grid.attach(hscroll, 0, 1, 1, 1)
        self.append(grid)

        click = Gtk.GestureClick()
        click.set_button(1)
        click.connect("pressed", self._on_pressed)
        self._canvas.add_controller(click)

        drag = Gtk.GestureDrag()
        drag.set_button(1)
        drag.connect("drag-begin", self._on_drag_begin)
        drag.connect("drag-update", self._on_drag_update)
        drag.connect("drag-end", self._on_drag_end)
        self._canvas.add_controller(drag)

        motion = Gtk.EventControllerMotion()
        motion.connect("motion", lambda _c, x, _y: setattr(self, "_last_pointer_x", float(x)))
        self._canvas.add_controller(motion)

        scroll_ctrl = Gtk.EventControllerScroll()
        scroll_ctrl.set_flags(Gtk.EventControllerScrollFlags.BOTH_AXES)
        scroll_ctrl.connect("scroll", self._on_wheel_scroll)
        self._canvas.add_controller(scroll_ctrl)

    # ------------------------------------------------------------------ Public API
    def set_midi_data(self, parsed: Optional[ParsedMidi]) -> None:
        self._notes_by_track.clear()
        self._starts_by_track.clear()
        self._max_dur_by_track.clear()
        self._pitch_span_by_track.clear()

        if parsed is None:
            self._tracks = []
            self._bar_times = []
            self._duration_sec = 0.0
            self._count_lbl.set_text("0 tracks")
            self._scroll_x = 0.0
            self._scroll_y = 0.0
            self._update_scrollbars()
            self._canvas.queue_draw()
            return

        self._tracks = list(parsed.tracks)
        self._bar_times = list(parsed.bar_times)
        self._duration_sec = max(1.0, float(parsed.duration_sec))
        self._count_lbl.set_text(f"{len(self._tracks)} track{'s' if len(self._tracks) != 1 else ''}")

        for n in parsed.notes:
            self._notes_by_track.setdefault(n.track, []).append(n)

        for trk in self._tracks:
            t_notes = self._notes_by_track.get(trk.index, [])
            t_notes.sort(key=lambda n: (n.start, n.pitch))
            self._starts_by_track[trk.index] = [n.start for n in t_notes]
            self._max_dur_by_track[trk.index] = max(((n.end - n.start) for n in t_notes), default=1.0)
            if t_notes:
                lo = min(n.pitch for n in t_notes)
                hi = max(n.pitch for n in t_notes)
                if hi - lo < 14:
                    mid = (lo + hi) // 2
                    lo = max(0, mid - 7)
                    hi = min(127, lo + 14)
                self._pitch_span_by_track[trk.index] = (lo, hi)
            else:
                self._pitch_span_by_track[trk.index] = (36, 84)

        self._scroll_x = 0.0
        self._scroll_y = 0.0
        self.fit_to_width()

    def set_track_states(
        self,
        muted: Set[int],
        solo: Set[int],
        gains: Optional[Dict[int, float]] = None,
        program_overrides: Optional[Dict[int, int]] = None,
    ) -> None:
        self._muted_tracks = set(muted)
        self._solo_tracks = set(solo)
        self._track_gains = dict(gains) if gains is not None else {}
        self._track_programs = dict(program_overrides) if program_overrides is not None else {}
        self._canvas.queue_draw()

    def set_selected_track(self, trk_idx: Optional[int]) -> None:
        self._selected_track = trk_idx
        self._canvas.queue_draw()

    def update_playback_state(
        self,
        current_time: float,
        active_keys: List[int],
        key_tracks: List[int],
    ) -> None:
        self._current_time = float(current_time)
        act_trks: Set[int] = set()
        for p in range(min(len(active_keys), len(key_tracks))):
            if active_keys[p] > 0:
                act_trks.add(int(key_tracks[p]))
        self._active_track_set = act_trks

        if self._follow_playhead and self._duration_sec > 0.0:
            timeline_w = max(120.0, self._canvas.get_width() - self.HEADER_W)
            px = self._current_time * self._px_per_sec
            if px < self._scroll_x + 12.0:
                self._set_scroll_x(max(0.0, px - timeline_w * 0.15))
            elif px > self._scroll_x + timeline_w * 0.82:
                self._set_scroll_x(max(0.0, px - timeline_w * 0.25))

        self._canvas.queue_draw()

    def fit_to_width(self) -> None:
        w = self._canvas.get_width()
        timeline_w = max(480.0, (w - self.HEADER_W) if w > self.HEADER_W + 80 else 720.0)
        if self._duration_sec > 0.0:
            self._px_per_sec = max(4.0, min(180.0, timeline_w / self._duration_sec))
        else:
            self._px_per_sec = 42.0
        self._set_scroll_x(0.0)
        self._update_scrollbars()
        self._canvas.queue_draw()

    # ------------------------------------------------------------------ Scroll & Zoom
    def _max_scroll_x(self) -> float:
        w = max(self.HEADER_W + 100.0, float(self._canvas.get_width()))
        timeline_w = w - self.HEADER_W
        total_w = self._duration_sec * self._px_per_sec + 40.0
        return max(0.0, total_w - timeline_w)

    def _max_scroll_y(self) -> float:
        h = max(self.RULER_H + self.LANE_H, float(self._canvas.get_height()))
        body_h = h - self.RULER_H
        total_h = len(self._tracks) * self.LANE_H
        return max(0.0, total_h - body_h)

    def _set_scroll_x(self, val: float) -> None:
        self._scroll_x = max(0.0, min(self._max_scroll_x(), float(val)))
        self._update_scrollbars()

    def _set_scroll_y(self, val: float) -> None:
        self._scroll_y = max(0.0, min(self._max_scroll_y(), float(val)))
        self._update_scrollbars()

    def _update_scrollbars(self) -> None:
        if self._syncing_adj:
            return
        self._syncing_adj = True
        try:
            w = max(self.HEADER_W + 100.0, float(self._canvas.get_width()))
            h = max(self.RULER_H + self.LANE_H, float(self._canvas.get_height()))
            tl_w = max(1.0, w - self.HEADER_W)
            body_h = max(1.0, h - self.RULER_H)

            tot_w = max(tl_w, self._duration_sec * self._px_per_sec + 40.0)
            tot_h = max(body_h, len(self._tracks) * self.LANE_H)

            self._hadj.configure(min(self._scroll_x, tot_w - tl_w), 0.0, tot_w, 32.0, tl_w * 0.5, tl_w)
            self._vadj.configure(min(self._scroll_y, tot_h - body_h), 0.0, tot_h, self.LANE_H, body_h * 0.75, body_h)
        finally:
            self._syncing_adj = False

    def _on_hscroll_changed(self, adj: Gtk.Adjustment) -> None:
        if self._syncing_adj:
            return
        self._scroll_x = float(adj.get_value())
        self._canvas.queue_draw()

    def _on_vscroll_changed(self, adj: Gtk.Adjustment) -> None:
        if self._syncing_adj:
            return
        self._scroll_y = float(adj.get_value())
        self._canvas.queue_draw()

    def _zoom_by(self, factor: float, anchor_x: Optional[float] = None) -> None:
        old_pps = self._px_per_sec
        new_pps = max(3.5, min(220.0, old_pps * factor))
        if abs(new_pps - old_pps) < 1e-4:
            return
        ax = self.HEADER_W + 120.0 if anchor_x is None else max(self.HEADER_W, anchor_x)
        t_anchor = (self._scroll_x + (ax - self.HEADER_W)) / old_pps
        self._px_per_sec = new_pps
        self._set_scroll_x(t_anchor * new_pps - (ax - self.HEADER_W))
        self._canvas.queue_draw()

    # ------------------------------------------------------------------ Hit Testing & Input
    @classmethod
    def _header_widget_rects(cls, lane_y: float) -> Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float], Tuple[float, float, float, float]]:
        m_rect = (cls.HEADER_W - 56.0, lane_y + 8.0, 22.0, 18.0)
        s_rect = (cls.HEADER_W - 30.0, lane_y + 8.0, 22.0, 18.0)
        g_rect = (14.0, lane_y + 39.0, cls.HEADER_W - 60.0, 10.0)
        return m_rect, s_rect, g_rect

    @staticmethod
    def _in_rect(x: float, y: float, r: Tuple[float, float, float, float]) -> bool:
        return r[0] <= x <= r[0] + r[2] and r[1] <= y <= r[1] + r[3]

    def _track_row_at_y(self, y: float) -> Optional[int]:
        if y < self.RULER_H or not self._tracks:
            return None
        row = int((y - self.RULER_H + self._scroll_y) // self.LANE_H)
        if 0 <= row < len(self._tracks):
            return row
        return None

    def _x_to_time(self, x: float) -> float:
        t = (self._scroll_x + max(0.0, x - self.HEADER_W)) / max(1e-4, self._px_per_sec)
        return max(0.0, min(self._duration_sec, t))

    def _on_pressed(self, _gest: Gtk.GestureClick, n_press: int, x: float, y: float) -> None:
        self._last_pointer_x = float(x)
        if not self._tracks:
            return

        if x >= self.HEADER_W:
            if self._on_seek:
                self._on_seek(self._x_to_time(x))
            return

        row = self._track_row_at_y(y)
        if row is None:
            return
        trk = self._tracks[row]
        lane_y = self.RULER_H + row * self.LANE_H - self._scroll_y
        m_rect, s_rect, g_rect = self._header_widget_rects(lane_y)

        if self._in_rect(x, y, m_rect):
            if self._on_toggle_mute:
                self._on_toggle_mute(trk.index)
            return
        if self._in_rect(x, y, s_rect):
            if self._on_toggle_solo:
                self._on_toggle_solo(trk.index)
            return
        if self._in_rect(x, y, (g_rect[0] - 4.0, g_rect[1] - 4.0, g_rect[2] + 8.0, g_rect[3] + 8.0)):
            if n_press == 2:
                if self._on_set_gain:
                    self._on_set_gain(trk.index, 1.0)
                return
            frac = max(0.0, min(1.0, (x - g_rect[0]) / max(1.0, g_rect[2])))
            if self._on_set_gain:
                self._on_set_gain(trk.index, round(frac * 2.0, 2))
            return

        if n_press == 2:
            if self._on_toggle_solo:
                self._on_toggle_solo(trk.index)
        elif self._on_select_track:
            self._on_select_track(trk.index)

    def _on_drag_begin(self, _gest: Gtk.GestureDrag, start_x: float, start_y: float) -> None:
        self._drag_mode = ""
        self._drag_track = None
        if not self._tracks:
            return
        if start_x >= self.HEADER_W:
            self._drag_mode = "seek"
            if self._on_seek:
                self._on_seek(self._x_to_time(start_x))
            return
        row = self._track_row_at_y(start_y)
        if row is None:
            return
        lane_y = self.RULER_H + row * self.LANE_H - self._scroll_y
        _, _, g_rect = self._header_widget_rects(lane_y)
        if self._in_rect(start_x, start_y, (g_rect[0] - 4.0, g_rect[1] - 4.0, g_rect[2] + 8.0, g_rect[3] + 8.0)):
            self._drag_mode = "gain"
            self._drag_track = self._tracks[row].index
            self._drag_gain_x0 = g_rect[0]
            self._drag_gain_w = g_rect[2]
            self._drag_start_x = start_x

    def _on_drag_update(self, gest: Gtk.GestureDrag, dx: float, _dy: float) -> None:
        ok, sx, _sy = gest.get_start_point()
        if not ok:
            return
        cur_x = sx + dx
        if self._drag_mode == "seek" and self._on_seek:
            self._on_seek(self._x_to_time(cur_x))
        elif self._drag_mode == "gain" and self._drag_track is not None and self._on_set_gain:
            frac = max(0.0, min(1.0, (cur_x - self._drag_gain_x0) / max(1.0, self._drag_gain_w)))
            self._on_set_gain(self._drag_track, round(frac * 2.0, 2))

    def _on_drag_end(self, _gest: Gtk.GestureDrag, _dx: float, _dy: float) -> None:
        self._drag_mode = ""
        self._drag_track = None

    def _on_wheel_scroll(self, ctrl: Gtk.EventControllerScroll, dx: float, dy: float) -> bool:
        state = ctrl.get_current_event_state()
        is_ctrl = bool(state & Gdk.ModifierType.CONTROL_MASK)
        is_shift = bool(state & Gdk.ModifierType.SHIFT_MASK)
        if is_ctrl:
            factor = 1.16 if dy < 0 else (1.0 / 1.16)
            self._zoom_by(factor, self._last_pointer_x)
            return True
        if is_shift or abs(dx) > abs(dy):
            step = dx if abs(dx) > 0.01 else dy
            self._set_scroll_x(self._scroll_x + step * 52.0)
            self._canvas.queue_draw()
            return True
        if self._max_scroll_y() > 0.0:
            self._set_scroll_y(self._scroll_y + dy * 42.0)
            self._canvas.queue_draw()
            return True
        self._set_scroll_x(self._scroll_x + dy * 52.0)
        self._canvas.queue_draw()
        return True

    # ------------------------------------------------------------------ Cairo Rendering
    def _is_track_audible(self, trk_idx: int) -> bool:
        if trk_idx in self._muted_tracks:
            return False
        if self._solo_tracks and trk_idx not in self._solo_tracks:
            return False
        return True

    def _on_draw(self, _area: Gtk.DrawingArea, cr: cairo.Context, width: int, height: int) -> None:
        if width <= 2 or height <= 2:
            return
        self._update_scrollbars()

        # Background
        cr.set_source_rgb(0.065, 0.078, 0.112)
        cr.rectangle(0, 0, width, height)
        cr.fill()

        if not self._tracks:
            cr.set_source_rgba(0.65, 0.72, 0.85, 0.65)
            cr.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
            cr.set_font_size(14.0)
            msg = "FL Studio Multi-Track Lanes — Open a MIDI or run AI MP3 → MIDI (Auto-Detect)"
            ext = cr.text_extents(msg)
            cr.move_to(max(20.0, (width - ext.width) * 0.5), height * 0.52)
            cr.show_text(msg)
            return

        # 1. Draw visible instrument lanes (right area)
        self._draw_lanes(cr, width, height)

        # 2. Draw top time/bar ruler + sticky channel headers
        self._draw_ruler(cr, width)
        self._draw_headers(cr, height)

        # 3. Top-left corner block
        cr.set_source_rgb(0.088, 0.106, 0.152)
        cr.rectangle(0, 0, self.HEADER_W, self.RULER_H)
        cr.fill()
        cr.set_source_rgba(1.0, 1.0, 1.0, 0.08)
        cr.set_line_width(1.0)
        cr.move_to(self.HEADER_W - 0.5, 0)
        cr.line_to(self.HEADER_W - 0.5, height)
        cr.move_to(0, self.RULER_H - 0.5)
        cr.line_to(width, self.RULER_H - 0.5)
        cr.stroke()

        cr.set_source_rgba(0.75, 0.80, 0.90, 0.75)
        cr.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        cr.set_font_size(10.5)
        cr.move_to(12.0, 17.0)
        cr.show_text(f"CHANNEL RACK ({len(self._tracks)})")

    def _draw_ruler(self, cr: cairo.Context, width: int) -> None:
        cr.save()
        cr.rectangle(self.HEADER_W, 0, max(1.0, width - self.HEADER_W), self.RULER_H)
        cr.clip()

        cr.set_source_rgb(0.088, 0.106, 0.152)
        cr.rectangle(self.HEADER_W, 0, width - self.HEADER_W, self.RULER_H)
        cr.fill()

        view_t0 = max(0.0, self._scroll_x / self._px_per_sec)
        view_t1 = (self._scroll_x + (width - self.HEADER_W)) / self._px_per_sec

        cr.select_font_face("monospace", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        cr.set_font_size(10.0)

        bar_num = 0
        last_lbl_x = -999.0
        for bt, is_bar in self._bar_times:
            if is_bar:
                bar_num += 1
            if bt < view_t0 - 1.0 or bt > view_t1 + 1.0:
                continue
            px = self.HEADER_W + bt * self._px_per_sec - self._scroll_x
            cr.set_source_rgba(0.65, 0.74, 0.90, 0.35 if is_bar else 0.14)
            cr.set_line_width(1.0)
            y0 = 14.0 if is_bar else 20.0
            cr.move_to(px + 0.5, y0)
            cr.line_to(px + 0.5, self.RULER_H)
            cr.stroke()
            if is_bar and (px - last_lbl_x) >= 28.0:
                last_lbl_x = px
                cr.set_source_rgba(0.80, 0.85, 0.95, 0.75)
                cr.move_to(px + 3.0, 11.5)
                cr.show_text(str(bar_num))

        # Playhead triangle cap
        ph_x = self.HEADER_W + self._current_time * self._px_per_sec - self._scroll_x
        if self.HEADER_W - 8.0 <= ph_x <= width + 8.0:
            cr.set_source_rgb(0.96, 0.76, 0.35)
            cr.move_to(ph_x - 5.5, self.RULER_H - 11.0)
            cr.line_to(ph_x + 5.5, self.RULER_H - 11.0)
            cr.line_to(ph_x, self.RULER_H - 1.0)
            cr.close_path()
            cr.fill()
        cr.restore()

    def _draw_lanes(self, cr: cairo.Context, width: int, height: int) -> None:
        cr.save()
        cr.rectangle(self.HEADER_W, self.RULER_H, max(1.0, width - self.HEADER_W), max(1.0, height - self.RULER_H))
        cr.clip()

        view_t0 = max(0.0, self._scroll_x / self._px_per_sec)
        view_t1 = (self._scroll_x + (width - self.HEADER_W)) / self._px_per_sec

        row_start = max(0, int(self._scroll_y // self.LANE_H))
        row_end = min(len(self._tracks), int((self._scroll_y + height - self.RULER_H) // self.LANE_H) + 2)

        for r in range(row_start, row_end):
            trk = self._tracks[r]
            ly = self.RULER_H + r * self.LANE_H - self._scroll_y
            is_sel = trk.index == self._selected_track
            if is_sel:
                cr.set_source_rgb(0.115, 0.145, 0.212)
            elif r % 2 == 0:
                cr.set_source_rgb(0.068, 0.082, 0.118)
            else:
                cr.set_source_rgb(0.082, 0.098, 0.140)
            cr.rectangle(self.HEADER_W, ly, width - self.HEADER_W, self.LANE_H)
            cr.fill()

            cr.set_source_rgba(1.0, 1.0, 1.0, 0.05)
            cr.set_line_width(1.0)
            cr.move_to(self.HEADER_W, ly + self.LANE_H - 0.5)
            cr.line_to(width, ly + self.LANE_H - 0.5)
            cr.stroke()

        # Bar & beat vertical grid lines
        for bt, is_bar in self._bar_times:
            if bt < view_t0 - 0.2 or bt > view_t1 + 0.2:
                continue
            px = self.HEADER_W + bt * self._px_per_sec - self._scroll_x
            cr.set_source_rgba(1.0, 1.0, 1.0, 0.09 if is_bar else 0.03)
            cr.set_line_width(1.0)
            cr.move_to(px + 0.5, self.RULER_H)
            cr.line_to(px + 0.5, height)
            cr.stroke()

        # Mini piano-roll note contours inside each visible lane
        for r in range(row_start, row_end):
            trk = self._tracks[r]
            t_notes = self._notes_by_track.get(trk.index)
            if not t_notes:
                continue
            starts = self._starts_by_track[trk.index]
            max_dur = self._max_dur_by_track.get(trk.index, 4.0)
            lo_p, hi_p = self._pitch_span_by_track.get(trk.index, (36, 84))
            p_span = max(1, hi_p - lo_p)

            ly = self.RULER_H + r * self.LANE_H - self._scroll_y
            inner_top = ly + 6.0
            inner_h = self.LANE_H - 12.0
            col_r, col_g, col_b = _hex_to_rgb(trk.color_hex)
            audible = self._is_track_audible(trk.index)
            gain = max(0.15, min(2.0, self._track_gains.get(trk.index, 1.0)))
            dim = 1.0 if audible else 0.22

            i0 = max(0, bisect.bisect_left(starts, view_t0 - max_dur - 0.2))
            i1 = bisect.bisect_right(starts, view_t1 + 0.1)

            for idx in range(i0, i1):
                n = t_notes[idx]
                if n.end < view_t0 or n.start > view_t1:
                    continue
                nx = self.HEADER_W + n.start * self._px_per_sec - self._scroll_x
                nw = max(2.2, (n.end - n.start) * self._px_per_sec)
                norm_p = max(0.0, min(1.0, (n.pitch - lo_p) / p_span))
                ny = inner_top + (1.0 - norm_p) * (inner_h - 4.0)
                nh = 4.2 if inner_h > 30 else 3.2

                is_hit = audible and (n.start <= self._current_time <= n.end)
                alpha = min(1.0, (0.48 + 0.50 * (n.velocity / 127.0)) * min(1.15, 0.55 + 0.45 * gain) * dim)
                if is_hit:
                    cr.set_source_rgba(min(1.0, col_r + 0.32), min(1.0, col_g + 0.32), min(1.0, col_b + 0.32), min(1.0, dim))
                    _rounded_rect(cr, nx - 0.5, ny - 0.8, nw + 1.0, nh + 1.6, 1.5)
                    cr.fill()
                else:
                    cr.set_source_rgba(col_r, col_g, col_b, alpha)
                    _rounded_rect(cr, nx, ny, nw, nh, 1.2)
                    cr.fill()

        # Live Golden Playhead
        ph_x = self.HEADER_W + self._current_time * self._px_per_sec - self._scroll_x
        if self.HEADER_W - 2.0 <= ph_x <= width + 2.0:
            cr.set_source_rgba(0.96, 0.76, 0.35, 0.16)
            cr.set_line_width(6.0)
            cr.move_to(ph_x, self.RULER_H)
            cr.line_to(ph_x, height)
            cr.stroke()

            cr.set_source_rgb(0.98, 0.80, 0.38)
            cr.set_line_width(1.6)
            cr.move_to(ph_x, self.RULER_H)
            cr.line_to(ph_x, height)
            cr.stroke()

        cr.restore()

    def _draw_headers(self, cr: cairo.Context, height: int) -> None:
        cr.save()
        cr.rectangle(0, self.RULER_H, self.HEADER_W, max(1.0, height - self.RULER_H))
        cr.clip()

        cr.set_source_rgb(0.082, 0.098, 0.142)
        cr.rectangle(0, self.RULER_H, self.HEADER_W, height - self.RULER_H)
        cr.fill()

        row_start = max(0, int(self._scroll_y // self.LANE_H))
        row_end = min(len(self._tracks), int((self._scroll_y + height - self.RULER_H) // self.LANE_H) + 2)

        for r in range(row_start, row_end):
            trk = self._tracks[r]
            ly = self.RULER_H + r * self.LANE_H - self._scroll_y
            is_sel = trk.index == self._selected_track
            is_muted = trk.index in self._muted_tracks
            is_solo = trk.index in self._solo_tracks
            audible = self._is_track_audible(trk.index)
            is_active_now = audible and (trk.index in self._active_track_set)
            col_r, col_g, col_b = _hex_to_rgb(trk.color_hex)

            # Card fill
            if is_sel:
                cr.set_source_rgb(0.145, 0.180, 0.262)
            elif r % 2 == 0:
                cr.set_source_rgb(0.094, 0.112, 0.160)
            else:
                cr.set_source_rgb(0.108, 0.128, 0.182)
            cr.rectangle(0, ly, self.HEADER_W, self.LANE_H)
            cr.fill()

            # Colored LED left strip (brightens on active note)
            led_alpha = 1.0 if is_active_now else (0.78 if audible else 0.25)
            cr.set_source_rgba(col_r, col_g, col_b, led_alpha)
            cr.rectangle(0, ly + 2.0, 6.0, self.LANE_H - 4.0)
            cr.fill()

            if is_active_now:
                cr.set_source_rgba(col_r, col_g, col_b, 0.18)
                cr.rectangle(6.0, ly + 2.0, 20.0, self.LANE_H - 4.0)
                cr.fill()

            # Track title + instrument subtitle
            text_alpha = 0.96 if audible else 0.48
            cr.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
            cr.set_font_size(11.5)
            cr.set_source_rgba(0.93, 0.95, 0.99, text_alpha)
            title = f"{r + 1:02d} {trk.name}"
            if len(title) > 21:
                title = title[:20] + "…"
            cr.move_to(14.0, ly + 18.0)
            cr.show_text(title)

            ov_prog = self._track_programs.get(trk.index)
            if trk.channel != 9 and ov_prog is not None and 0 <= ov_prog < len(GM_INSTRUMENTS):
                inst_label = GM_INSTRUMENTS[ov_prog]
            else:
                inst_label = trk.instrument_name
            sub = f"{inst_label} • {trk.note_count}"
            if len(sub) > 27:
                sub = sub[:26] + "…"
            cr.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
            cr.set_font_size(9.5)
            cr.set_source_rgba(0.68, 0.74, 0.86, 0.80 if audible else 0.42)
            cr.move_to(14.0, ly + 32.0)
            cr.show_text(sub)

            # Inline M / S pills & mini Volume slider
            m_rect, s_rect, g_rect = self._header_widget_rects(ly)

            if is_muted:
                cr.set_source_rgb(0.85, 0.33, 0.31)
            else:
                cr.set_source_rgba(1.0, 1.0, 1.0, 0.08)
            _rounded_rect(cr, *m_rect, 4.0)
            cr.fill()
            cr.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
            cr.set_font_size(9.5)
            cr.set_source_rgb(1.0, 1.0, 1.0) if is_muted else cr.set_source_rgba(0.80, 0.84, 0.92, 0.85)
            cr.move_to(m_rect[0] + 6.5, m_rect[1] + 12.5)
            cr.show_text("M")

            if is_solo:
                cr.set_source_rgb(0.96, 0.76, 0.35)
            else:
                cr.set_source_rgba(1.0, 1.0, 1.0, 0.08)
            _rounded_rect(cr, *s_rect, 4.0)
            cr.fill()
            cr.set_source_rgb(0.08, 0.09, 0.12) if is_solo else cr.set_source_rgba(0.80, 0.84, 0.92, 0.85)
            cr.move_to(s_rect[0] + 7.5, s_rect[1] + 12.5)
            cr.show_text("S")

            # Gain trough (0%..200%) + 100% centered reference tick
            gain = max(0.0, min(2.0, self._track_gains.get(trk.index, 1.0)))
            gx, gy, gw, gh = g_rect
            cr.set_source_rgba(1.0, 1.0, 1.0, 0.10)
            _rounded_rect(cr, gx, gy + 2.0, gw, 5.0, 2.5)
            cr.fill()

            fill_w = max(0.0, min(gw, gw * (gain / 2.0)))
            cr.set_source_rgba(col_r, col_g, col_b, 0.85 if audible else 0.30)
            _rounded_rect(cr, gx, gy + 2.0, fill_w, 5.0, 2.5)
            cr.fill()

            # 100% reference marker (center of 0%..200% bar)
            ref_x = gx + gw * 0.5
            cr.set_source_rgba(1.0, 1.0, 1.0, 0.35)
            cr.set_line_width(1.0)
            cr.move_to(ref_x, gy + 0.5)
            cr.line_to(ref_x, gy + 8.5)
            cr.stroke()

            # Gain knob
            cr.set_source_rgb(0.95, 0.96, 0.98)
            cr.arc(gx + fill_w, gy + 4.5, 4.2, 0, 2.0 * math.pi)
            cr.fill()

            # Gain % readout
            cr.select_font_face("monospace", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
            cr.set_font_size(9.0)
            cr.set_source_rgba(0.84, 0.88, 0.96, 0.80)
            cr.move_to(gx + gw + 6.0, gy + 7.5)
            cr.show_text(f"{int(round(gain * 100)):3d}%")

            # Bottom divider + active selection highlight
            if is_sel:
                cr.set_source_rgba(0.96, 0.76, 0.35, 0.70)
                cr.set_line_width(1.4)
                cr.rectangle(0.7, ly + 0.7, self.HEADER_W - 1.4, self.LANE_H - 1.4)
                cr.stroke()
            else:
                cr.set_source_rgba(1.0, 1.0, 1.0, 0.06)
                cr.set_line_width(1.0)
                cr.move_to(0, ly + self.LANE_H - 0.5)
                cr.line_to(self.HEADER_W, ly + self.LANE_H - 0.5)
                cr.stroke()

        cr.restore()

import React, {
  useRef, useEffect, useCallback, useState, useMemo,
} from 'react';
import type { DrumScore, DrumEvent, EditTool } from '../types/drum';

// ── Layout constants ──────────────────────────────────────────────────────────
const ROW_H        = 36;   // px per instrument row
const HEADER_W     = 96;   // px for instrument label column
const BEAT_W       = 56;   // px per beat (quarter note)
const SUB_W        = BEAT_W / 4;  // px per 16th-note cell
const HEADER_H     = 28;   // px for bar/beat header
const NOTE_RADIUS  = 10;   // px radius of note dot
const SCROLL_SPD   = 32;

// ── Colours (CSS vars resolved at render time) ────────────────────────────────
const GRID_BG       = '#0d0d0d';
const GRID_LINE     = 'rgba(255,255,255,0.07)';
const BEAT_LINE     = 'rgba(255,255,255,0.18)';
const BAR_LINE      = 'rgba(255,255,255,0.38)';
const HEADER_BG     = '#161616';
const LABEL_COLOR   = 'rgba(255,255,255,0.75)';
const PLAYHEAD_CLR  = '#ef9f27';
const SELECT_FILL   = 'rgba(55,138,221,0.18)';
const SELECT_STROKE = '#378add';
const LOW_CONF_CLR  = 'rgba(255,200,50,0.55)'; // overlay for low-confidence notes

interface Props {
  score:        DrumScore;
  tool:         EditTool;
  currentTime:  number;
  onScoreChange:(score: DrumScore) => void;
  onHitPreview: (instrument: string, velocity: number) => void;
}

interface Rect { x: number; y: number; w: number; h: number; }

// ── Helpers ───────────────────────────────────────────────────────────────────

function rowIndex(instrument: string, instruments: string[]): number {
  return instruments.indexOf(instrument);
}

function timeToX(timeSec: number, bpm: number): number {
  // beats = timeSec / (60/bpm)
  return HEADER_W + (timeSec / (60 / bpm)) * BEAT_W;
}

function xToTime(x: number, bpm: number): number {
  return ((x - HEADER_W) / BEAT_W) * (60 / bpm);
}

function snapToGrid(timeSec: number, bpm: number): number {
  const subDur = (60 / bpm) / 4;   // 16th note duration
  return Math.round(timeSec / subDur) * subDur;
}

function gridTimeToBarBeatSub(
  timeSec: number, bpm: number,
): { bar: number; beat: number; subdivision: number } {
  const beatDur   = 60 / bpm;
  const totalBeats = timeSec / beatDur;
  const bar         = Math.floor(totalBeats / 4) + 1;
  const beat        = Math.floor(totalBeats % 4) + 1;
  const subdivision = Math.floor((totalBeats % 1) * 4) + 1;
  return { bar, beat, subdivision };
}

function noteAt(
  cx: number, cy: number,
  events: DrumEvent[],
  instruments: string[],
  bpm: number,
  scrollX: number,
): DrumEvent | null {
  for (const ev of events) {
    const ex = timeToX(ev.time_sec, bpm) - scrollX;
    const ey = HEADER_H + rowIndex(ev.instrument, instruments) * ROW_H + ROW_H / 2;
    const dx = cx - ex, dy = cy - ey;
    if (Math.sqrt(dx * dx + dy * dy) <= NOTE_RADIUS + 4) return ev;
  }
  return null;
}

// ── Component ─────────────────────────────────────────────────────────────────

export const PianoRoll: React.FC<Props> = ({
  score, tool, currentTime, onScoreChange, onHitPreview,
}) => {
  const canvasRef  = useRef<HTMLCanvasElement>(null);
  const wrapRef    = useRef<HTMLDivElement>(null);
  const scrollXRef = useRef(0);
  const [scrollX, setScrollX] = useState(0);
  const [selRect,  setSelRect] = useState<Rect | null>(null);
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const dragStartRef = useRef<{ x: number; y: number } | null>(null);

  const instruments = useMemo(
    () => Object.keys(score.instruments),
    [score.instruments],
  );

  const canvasH = HEADER_H + instruments.length * ROW_H;
  const totalBeats = (score.meta.duration_sec / (60 / score.meta.bpm));
  const canvasW  = HEADER_W + totalBeats * BEAT_W + 120;

  // ── Draw ──────────────────────────────────────────────────────────────────

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx    = canvas.getContext('2d')!;
    const dpr    = window.devicePixelRatio || 1;
    const W      = canvas.offsetWidth;
    const H      = canvasH;

    canvas.width  = W * dpr;
    canvas.height = H * dpr;
    ctx.scale(dpr, dpr);

    const sx = scrollXRef.current;
    const bpm = score.meta.bpm;

    // ── Background ──────────────────────────────────────────────────────────
    ctx.fillStyle = GRID_BG;
    ctx.fillRect(0, 0, W, H);

    // ── Alternating row tint ─────────────────────────────────────────────────
    instruments.forEach((_, i) => {
      if (i % 2 === 1) {
        ctx.fillStyle = 'rgba(255,255,255,0.025)';
        ctx.fillRect(0, HEADER_H + i * ROW_H, W, ROW_H);
      }
    });

    // ── Vertical grid lines ──────────────────────────────────────────────────
    const totalSubs = Math.ceil(totalBeats * 4) + 8;
    for (let s = 0; s <= totalSubs; s++) {
      const x = HEADER_W + s * SUB_W - sx;
      if (x < HEADER_W || x > W) continue;
      const isBar  = s % 16 === 0;
      const isBeat = s % 4  === 0;
      ctx.strokeStyle = isBar ? BAR_LINE : isBeat ? BEAT_LINE : GRID_LINE;
      ctx.lineWidth   = isBar ? 1.2 : 0.5;
      ctx.beginPath();
      ctx.moveTo(x, HEADER_H);
      ctx.lineTo(x, H);
      ctx.stroke();
    }

    // ── Horizontal row lines ─────────────────────────────────────────────────
    instruments.forEach((_, i) => {
      const y = HEADER_H + (i + 1) * ROW_H;
      ctx.strokeStyle = GRID_LINE;
      ctx.lineWidth   = 0.5;
      ctx.beginPath();
      ctx.moveTo(HEADER_W, y);
      ctx.lineTo(W, y);
      ctx.stroke();
    });

    // ── Playhead ──────────────────────────────────────────────────────────────
    const playX = timeToX(currentTime, bpm) - sx;
    if (playX >= HEADER_W && playX <= W) {
      ctx.strokeStyle = PLAYHEAD_CLR;
      ctx.lineWidth   = 1.5;
      ctx.beginPath();
      ctx.moveTo(playX, HEADER_H);
      ctx.lineTo(playX, H);
      ctx.stroke();
      // Triangle head
      ctx.fillStyle = PLAYHEAD_CLR;
      ctx.beginPath();
      ctx.moveTo(playX - 6, HEADER_H);
      ctx.lineTo(playX + 6, HEADER_H);
      ctx.lineTo(playX, HEADER_H + 10);
      ctx.fill();
    }

    // ── Notes ────────────────────────────────────────────────────────────────
    for (const ev of score.events) {
      const ex   = timeToX(ev.time_sec, bpm) - sx;
      if (ex < HEADER_W - NOTE_RADIUS || ex > W + NOTE_RADIUS) continue;

      const rowI = rowIndex(ev.instrument, instruments);
      if (rowI < 0) continue;
      const ey   = HEADER_H + rowI * ROW_H + ROW_H / 2;
      const color = score.instruments[ev.instrument]?.color ?? '#888';
      const vel01 = ev.velocity / 127;
      const r     = NOTE_RADIUS * (0.6 + 0.4 * vel01);
      const isSelected = selectedIds.has(ev.id);

      // Glow for high-velocity
      if (vel01 > 0.7) {
        ctx.shadowColor = color;
        ctx.shadowBlur  = 6;
      }

      ctx.beginPath();
      ctx.arc(ex, ey, r, 0, Math.PI * 2);
      ctx.fillStyle   = color;
      ctx.globalAlpha = 0.85 + 0.15 * vel01;
      ctx.fill();
      ctx.shadowBlur  = 0;
      ctx.globalAlpha = 1;

      // Selected ring
      if (isSelected) {
        ctx.beginPath();
        ctx.arc(ex, ey, r + 3, 0, Math.PI * 2);
        ctx.strokeStyle = SELECT_STROKE;
        ctx.lineWidth   = 2;
        ctx.stroke();
      }

      // Low-confidence indicator
      if (ev.confidence < 0.6) {
        ctx.beginPath();
        ctx.arc(ex, ey, r, 0, Math.PI * 2);
        ctx.fillStyle = LOW_CONF_CLR;
        ctx.fill();
      }
    }

    // ── Header ────────────────────────────────────────────────────────────────
    ctx.fillStyle = HEADER_BG;
    ctx.fillRect(0, 0, W, HEADER_H);
    ctx.fillRect(0, 0, HEADER_W, H);

    // Bar / beat labels
    ctx.fillStyle = LABEL_COLOR;
    ctx.font      = '11px "Inter", system-ui, sans-serif';
    ctx.textAlign = 'center';
    for (let s = 0; s <= totalSubs; s += 4) {
      const x = HEADER_W + s * SUB_W - sx;
      if (x < HEADER_W || x > W) continue;
      const bar  = Math.floor(s / 16) + 1;
      const beat = Math.floor((s % 16) / 4) + 1;
      const label = beat === 1 ? `${bar}` : `${bar}.${beat}`;
      ctx.globalAlpha = beat === 1 ? 0.9 : 0.45;
      ctx.fillText(label, x, HEADER_H - 6);
    }
    ctx.globalAlpha = 1;

    // Instrument labels
    ctx.textAlign = 'left';
    ctx.font      = '12px "Inter", system-ui, sans-serif';
    instruments.forEach((key, i) => {
      const y     = HEADER_H + i * ROW_H + ROW_H / 2 + 4;
      const color = score.instruments[key]?.color ?? '#aaa';
      // Colored dot
      ctx.beginPath();
      ctx.arc(14, HEADER_H + i * ROW_H + ROW_H / 2, 5, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.fillStyle = LABEL_COLOR;
      ctx.fillText(score.instruments[key]?.label ?? key, 24, y);
    });

    // ── Selection rectangle ───────────────────────────────────────────────────
    if (selRect) {
      ctx.strokeStyle = SELECT_STROKE;
      ctx.fillStyle   = SELECT_FILL;
      ctx.lineWidth   = 1;
      ctx.beginPath();
      ctx.roundRect(selRect.x, selRect.y, selRect.w, selRect.h, 3);
      ctx.fill();
      ctx.stroke();
    }
  }, [score, instruments, currentTime, selRect, selectedIds, canvasH, totalBeats]);

  // ── Resize / redraw ───────────────────────────────────────────────────────

  useEffect(() => {
    const obs = new ResizeObserver(() => draw());
    if (canvasRef.current) obs.observe(canvasRef.current.parentElement!);
    return () => obs.disconnect();
  }, [draw]);

  useEffect(() => { draw(); }, [draw]);

  // ── Scroll ────────────────────────────────────────────────────────────────

  const onWheel = useCallback((e: React.WheelEvent) => {
    e.preventDefault();
    const maxScroll = canvasW - (canvasRef.current?.offsetWidth ?? 800);
    const next = Math.max(0, Math.min(maxScroll, scrollXRef.current + e.deltaY * 0.8));
    scrollXRef.current = next;
    setScrollX(next);
  }, [canvasW]);

  // ── Pointer interactions ──────────────────────────────────────────────────

  const getCanvasXY = (e: React.MouseEvent): [number, number] => {
    const rect = canvasRef.current!.getBoundingClientRect();
    return [e.clientX - rect.left, e.clientY - rect.top];
  };

  const onMouseDown = useCallback((e: React.MouseEvent) => {
    if (!canvasRef.current) return;
    const [cx, cy] = getCanvasXY(e);
    const sx = scrollXRef.current;
    const bpm = score.meta.bpm;

    if (cx < HEADER_W) return; // ignore label area

    if (tool === 'draw') {
      // Find which row was clicked
      const rowI = Math.floor((cy - HEADER_H) / ROW_H);
      if (rowI < 0 || rowI >= instruments.length) return;
      const instrument = instruments[rowI];

      // Snap time to 16th-note grid
      const rawTime = xToTime(cx + sx, bpm);
      const snapped = Math.max(0, snapToGrid(rawTime, bpm));
      const { bar, beat, subdivision } = gridTimeToBarBeatSub(snapped, bpm);

      const newEvent: DrumEvent = {
        id:           `evt_${Date.now().toString(36)}`,
        instrument,
        time_sec:     snapped,
        bar, beat, subdivision,
        duration_sec: 0.05,
        velocity:     100,
        confidence:   1.0,
      };

      // Prevent duplicate at same grid cell
      const duplicate = score.events.some(
        (ev) => ev.instrument === instrument &&
                Math.abs(ev.time_sec - snapped) < 0.01,
      );
      if (!duplicate) {
        onScoreChange({ ...score, events: [...score.events, newEvent] });
        onHitPreview(instrument, 100);
      }
    }

    if (tool === 'erase') {
      const hit = noteAt(cx, cy, score.events, instruments, bpm, sx);
      if (hit) {
        onScoreChange({ ...score, events: score.events.filter((ev) => ev.id !== hit.id) });
      }
    }

    if (tool === 'select') {
      dragStartRef.current = { x: cx, y: cy };
      setSelRect({ x: cx, y: cy, w: 0, h: 0 });
      setSelectedIds(new Set());
    }
  }, [tool, score, instruments, onScoreChange, onHitPreview]);

  const onMouseMove = useCallback((e: React.MouseEvent) => {
    if (tool !== 'select' || !dragStartRef.current) return;
    const [cx, cy] = getCanvasXY(e);
    const { x: sx2, y: sy2 } = dragStartRef.current;
    setSelRect({
      x: Math.min(cx, sx2),
      y: Math.min(cy, sy2),
      w: Math.abs(cx - sx2),
      h: Math.abs(cy - sy2),
    });
  }, [tool]);

  const onMouseUp = useCallback(() => {
    if (tool === 'select' && selRect) {
      const bpm   = score.meta.bpm;
      const sx    = scrollXRef.current;
      const ids   = new Set<string>();
      for (const ev of score.events) {
        const ex  = timeToX(ev.time_sec, bpm) - sx;
        const ri  = rowIndex(ev.instrument, instruments);
        const ey  = HEADER_H + ri * ROW_H + ROW_H / 2;
        if (
          ex >= selRect.x && ex <= selRect.x + selRect.w &&
          ey >= selRect.y && ey <= selRect.y + selRect.h
        ) ids.add(ev.id);
      }
      setSelectedIds(ids);
      setSelRect(null);
      dragStartRef.current = null;
    }
  }, [tool, selRect, score, instruments]);

  const onKeyDown = useCallback((e: React.KeyboardEvent) => {
    if ((e.key === 'Delete' || e.key === 'Backspace') && selectedIds.size > 0) {
      onScoreChange({ ...score, events: score.events.filter((ev) => !selectedIds.has(ev.id)) });
      setSelectedIds(new Set());
    }
  }, [selectedIds, score, onScoreChange]);

  return (
    <div
      ref={wrapRef}
      className="piano-roll-wrap"
      tabIndex={0}
      onKeyDown={onKeyDown}
      style={{ outline: 'none' }}
    >
      <canvas
        ref={canvasRef}
        className="piano-roll-canvas"
        style={{ width: '100%', height: canvasH }}
        onWheel={onWheel}
        onMouseDown={onMouseDown}
        onMouseMove={onMouseMove}
        onMouseUp={onMouseUp}
        onMouseLeave={onMouseUp}
      />
    </div>
  );
};

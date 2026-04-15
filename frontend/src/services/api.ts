import type { DrumScore, ProgressMessage } from '../types/drum';

const API_BASE = import.meta.env.VITE_API_URL ?? 'http://localhost:8000';
const WS_BASE  = API_BASE.replace(/^http/, 'ws');

// ── Upload ────────────────────────────────────────────────────────────────────

export async function uploadAudio(
  file: File,
  title?: string,
): Promise<{ task_id: string }> {
  const form = new FormData();
  form.append('file', file);
  if (title) form.append('title', title);

  const res = await fetch(`${API_BASE}/upload`, { method: 'POST', body: form });
  if (!res.ok) throw new Error(`Upload failed: ${res.status}`);
  return res.json();
}

// ── WebSocket progress ────────────────────────────────────────────────────────

export function openProgressSocket(
  taskId: string,
  onMessage: (msg: ProgressMessage) => void,
  onError?: (err: Event) => void,
): WebSocket {
  const ws = new WebSocket(`${WS_BASE}/ws/${taskId}`);

  ws.onmessage = (e) => {
    try {
      const msg: ProgressMessage = JSON.parse(e.data);
      onMessage(msg);
    } catch {
      /* ignore malformed frames */
    }
  };

  if (onError) ws.onerror = onError;
  return ws;
}

// ── Score CRUD ────────────────────────────────────────────────────────────────

export async function fetchScore(taskId: string): Promise<DrumScore> {
  const res = await fetch(`${API_BASE}/score/${taskId}`);
  if (!res.ok) throw new Error(`Score fetch failed: ${res.status}`);
  return res.json();
}

export async function saveScore(taskId: string, score: DrumScore): Promise<void> {
  const res = await fetch(`${API_BASE}/score/${taskId}`, {
    method:  'POST',
    headers: { 'Content-Type': 'application/json' },
    body:    JSON.stringify(score),
  });
  if (!res.ok) throw new Error(`Save failed: ${res.status}`);
}

// ── MIDI export (client-side, no extra backend endpoint needed) ───────────────

export function exportMidi(score: DrumScore): void {
  // Builds a minimal Type-1 MIDI file in the browser.
  // For a production-grade export, pipe through the backend instead.
  const bpm       = score.meta.bpm;
  const tempo     = Math.round(60_000_000 / bpm); // microseconds per beat
  const tpq       = 480;                            // ticks per quarter note

  function varLen(n: number): number[] {
    const bytes: number[] = [];
    bytes.unshift(n & 0x7f);
    n >>= 7;
    while (n > 0) { bytes.unshift((n & 0x7f) | 0x80); n >>= 7; }
    return bytes;
  }

  function int32BE(n: number): number[] {
    return [(n >> 24) & 0xff, (n >> 16) & 0xff, (n >> 8) & 0xff, n & 0xff];
  }
  function int16BE(n: number): number[] {
    return [(n >> 8) & 0xff, n & 0xff];
  }

  // Track 0: tempo
  const t0Events: number[] = [
    ...varLen(0), 0xff, 0x51, 0x03,
    (tempo >> 16) & 0xff, (tempo >> 8) & 0xff, tempo & 0xff,
    ...varLen(0), 0xff, 0x2f, 0x00,   // end-of-track
  ];
  const t0 = [
    0x4d, 0x54, 0x72, 0x6b,          // "MTrk"
    ...int32BE(t0Events.length),
    ...t0Events,
  ];

  // Track 1: drum notes (channel 9 = MIDI percussion)
  const noteEvents: Array<[number, number[]]> = [];
  for (const ev of score.events) {
    const instruments = score.instruments as Record<string, { midi_note: number }>;
    const midiNote = instruments[ev.instrument]?.midi_note ?? 38;
    const tick     = Math.round(ev.time_sec * (bpm / 60) * tpq);
    noteEvents.push([tick, [0x99, midiNote, ev.velocity]]);           // note on
    noteEvents.push([tick + 24, [0x89, midiNote, 0]]);               // note off
  }
  noteEvents.sort((a, b) => a[0] - b[0]);

  const t1Events: number[] = [];
  let prevTick = 0;
  for (const [tick, data] of noteEvents) {
    t1Events.push(...varLen(tick - prevTick), ...data);
    prevTick = tick;
  }
  t1Events.push(...varLen(0), 0xff, 0x2f, 0x00);

  const t1 = [
    0x4d, 0x54, 0x72, 0x6b,
    ...int32BE(t1Events.length),
    ...t1Events,
  ];

  // Header chunk
  const header = [
    0x4d, 0x54, 0x68, 0x64,          // "MThd"
    0x00, 0x00, 0x00, 0x06,           // chunk length = 6
    ...int16BE(1),                    // format 1
    ...int16BE(2),                    // 2 tracks
    ...int16BE(tpq),
  ];

  const blob = new Blob(
    [new Uint8Array([...header, ...t0, ...t1])],
    { type: 'audio/midi' },
  );
  const a  = document.createElement('a');
  a.href   = URL.createObjectURL(blob);
  a.download = `${score.meta.title || 'drums'}.mid`;
  a.click();
  URL.revokeObjectURL(a.href);
}

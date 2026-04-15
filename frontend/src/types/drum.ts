// ── DrumScore JSON schema (mirrors backend formatter.py) ─────────────────────

export interface DrumMeta {
  title:                 string;
  bpm:                   number;
  time_signature:        [number, number];
  subdivisions_per_beat: number;
  total_bars:            number;
  duration_sec:          number;
  source_file:           string;
}

export interface InstrumentDef {
  label:     string;
  midi_note: number;
  color:     string;
}

export interface DrumEvent {
  id:           string;
  instrument:   string;
  time_sec:     number;
  bar:          number;
  beat:         number;
  subdivision:  number;
  duration_sec: number;
  velocity:     number;   // 1–127
  confidence:   number;   // 0.0–1.0
}

export interface DrumScore {
  meta:        DrumMeta;
  instruments: Record<string, InstrumentDef>;
  events:      DrumEvent[];
}

// ── UI state ──────────────────────────────────────────────────────────────────

export type EditTool = 'draw' | 'erase' | 'select';

export interface GridCell {
  bar:         number;
  beat:        number;
  subdivision: number;
}

// ── Pipeline progress ─────────────────────────────────────────────────────────

export type PipelineStage =
  | 'idle'
  | 'queued'
  | 'separating'
  | 'transcribing'
  | 'formatting'
  | 'done'
  | 'error';

export interface ProgressMessage {
  task_id:  string;
  stage:    PipelineStage;
  progress: number;
  message:  string;
  data?:    DrumScore;
}

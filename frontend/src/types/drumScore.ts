export interface DrumInstrument {
  label: string;
  midi_note: number;
  color: string;
}

export interface DrumEvent {
  id: string;
  instrument: string;
  time_sec: number;
  bar: number;
  beat: number;
  subdivision: number;
  duration_sec: number;
  velocity: number;       // 0–127
  confidence: number;     // 0.0–1.0
}

export interface DrumScoreMeta {
  title: string;
  bpm: number;
  time_signature: [number, number];
  total_bars: number;
  duration_sec: number;
  source_file: string;
}

export interface DrumScore {
  meta: DrumScoreMeta;
  instruments: Record<string, DrumInstrument>;
  events: DrumEvent[];
}

export type TaskStage =
  | 'queued'
  | 'separating'
  | 'transcribing'
  | 'formatting'
  | 'done'
  | 'error';

export interface TaskProgress {
  task_id: string;
  stage: TaskStage;
  progress: number;
  message: string;
  data?: DrumScore | null;
}

// Grid constants
export const SUBDIVISIONS = 4;          // 16th-note resolution
export const INSTRUMENT_ORDER = [
  'crash', 'ride', 'hihat_open', 'hihat', 'snare', 'kick',
] as const;

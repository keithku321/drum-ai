import React from 'react';
import type { EditTool, DrumScore } from '../types/drum';
import { exportMidi } from '../services/api';
import { saveScore }  from '../services/api';

interface Props {
  score:       DrumScore;
  taskId:      string;
  tool:        EditTool;
  onToolChange:(t: EditTool) => void;
  playing:     boolean;
  ready:       boolean;
  onPlay:      () => void;
  onStop:      () => void;
  onPause:     () => void;
  currentTime: number;
  onBpmChange: (bpm: number) => void;
}

export const Toolbar: React.FC<Props> = ({
  score, taskId, tool, onToolChange,
  playing, ready, onPlay, onStop, onPause,
  currentTime, onBpmChange,
}) => {
  const fmt = (s: number) => {
    const m = Math.floor(s / 60).toString().padStart(2, '0');
    const sec = (s % 60).toFixed(1).padStart(4, '0');
    return `${m}:${sec}`;
  };

  const handleSave = async () => {
    try { await saveScore(taskId, score); alert('Saved ✓'); }
    catch { alert('Save failed'); }
  };

  return (
    <div className="toolbar">
      {/* Transport */}
      <div className="toolbar-group">
        <button
          className="btn-icon"
          title="Stop"
          onClick={onStop}
          disabled={!ready}
        >⏹</button>
        <button
          className="btn-icon btn-play"
          title={playing ? 'Pause' : 'Play'}
          onClick={playing ? onPause : onPlay}
          disabled={!ready}
        >{playing ? '⏸' : '▶'}</button>
        <span className="time-display">{fmt(currentTime)}</span>
      </div>

      {/* BPM */}
      <div className="toolbar-group">
        <label className="toolbar-label">BPM</label>
        <input
          className="bpm-input"
          type="number"
          min={40}
          max={300}
          value={score.meta.bpm}
          onChange={(e) => onBpmChange(Number(e.target.value))}
        />
      </div>

      {/* Edit tools */}
      <div className="toolbar-group">
        {(['draw', 'erase', 'select'] as EditTool[]).map((t) => (
          <button
            key={t}
            className={`btn-tool ${tool === t ? 'active' : ''}`}
            onClick={() => onToolChange(t)}
            title={t.charAt(0).toUpperCase() + t.slice(1)}
          >
            {t === 'draw'   ? '✏️' : t === 'erase' ? '🗑' : '↖️'}
          </button>
        ))}
      </div>

      {/* Export */}
      <div className="toolbar-group toolbar-right">
        <button className="btn-secondary" onClick={handleSave}>Save</button>
        <button className="btn-secondary" onClick={() => exportMidi(score)}>
          Export MIDI
        </button>
      </div>
    </div>
  );
};

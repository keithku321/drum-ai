import React, { useState, useCallback } from 'react';
import type { DrumScore, EditTool } from '../types/drum';
import { PianoRoll } from './PianoRoll';
import { Toolbar   } from './Toolbar';
import { usePlayback } from '../hooks/usePlayback';

interface Props {
  score:        DrumScore;
  taskId:       string;
  onScoreChange:(s: DrumScore) => void;
}

export const DrumEditor: React.FC<Props> = ({ score, taskId, onScoreChange }) => {
  const [tool, setTool] = useState<EditTool>('draw');

  const {
    ready, playing, currentTime,
    play, stop, pause, previewHit,
  } = usePlayback(score);

  const handleBpmChange = useCallback((bpm: number) => {
    onScoreChange({ ...score, meta: { ...score.meta, bpm } });
  }, [score, onScoreChange]);

  return (
    <div className="drum-editor">
      <Toolbar
        score={score}
        taskId={taskId}
        tool={tool}
        onToolChange={setTool}
        playing={playing}
        ready={ready}
        onPlay={play}
        onStop={stop}
        onPause={pause}
        currentTime={currentTime}
        onBpmChange={handleBpmChange}
      />
      <div className="editor-meta">
        <span className="meta-title">{score.meta.title}</span>
        <span className="meta-info">
          {score.meta.bpm} BPM &nbsp;·&nbsp;
          {score.meta.time_signature[0]}/{score.meta.time_signature[1]} &nbsp;·&nbsp;
          {score.events.length} hits &nbsp;·&nbsp;
          {score.meta.total_bars} bars
        </span>
        {!ready && (
          <span className="meta-loading">Loading samples…</span>
        )}
      </div>
      <div className="piano-roll-container">
        <PianoRoll
          score={score}
          tool={tool}
          currentTime={currentTime}
          onScoreChange={onScoreChange}
          onHitPreview={previewHit}
        />
      </div>
      <div className="editor-legend">
        <span className="legend-title">Legend</span>
        {Object.entries(score.instruments).map(([key, def]) => (
          <span key={key} className="legend-item">
            <span className="legend-dot" style={{ background: def.color }} />
            {def.label}
          </span>
        ))}
        <span className="legend-item legend-conf">
          <span className="legend-dot" style={{ background: 'rgba(255,200,50,0.6)' }} />
          Low confidence
        </span>
      </div>
    </div>
  );
};

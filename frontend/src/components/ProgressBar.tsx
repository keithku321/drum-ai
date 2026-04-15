import React from 'react';
import type { PipelineStage } from '../types/drum';

interface Props {
  stage: PipelineStage;
  progress: number;
  message: string;
}

const STAGE_LABELS: Record<PipelineStage, string> = {
  idle: 'Idle',
  queued: 'Queued',
  separating: 'Separating drums',
  transcribing: 'Transcribing',
  formatting: 'Formatting',
  done: 'Done',
  error: 'Error',
};

export const ProgressBar: React.FC<Props> = ({ stage, progress, message }) => {
  if (stage === 'idle') return null;

  const isError = stage === 'error';
  const isDone = stage === 'done';

  return (
    <div className="progress-wrap">
      <div className="progress-header">
        <span className="progress-stage">{STAGE_LABELS[stage]}</span>
        <span className="progress-pct">{progress}%</span>
      </div>
      <div className="progress-track">
        <div
          className={`progress-fill ${isError ? 'error' : ''} ${isDone ? 'done' : ''}`}
          style={{ width: `${progress}%` }}
        />
      </div>
      <p className="progress-message">{message}</p>
    </div>
  );
};

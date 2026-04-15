import React, { useCallback, useRef, useState } from 'react';
import { uploadAudio } from '../services/api';

interface Props {
  onTaskCreated: (taskId: string) => void;
}

export const UploadPanel: React.FC<Props> = ({ onTaskCreated }) => {
  const [dragging,   setDragging]   = useState(false);
  const [uploading,  setUploading]  = useState(false);
  const [error,      setError]      = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleFile = useCallback(async (file: File) => {
    setError(null);
    setUploading(true);
    try {
      const { task_id } = await uploadAudio(file, file.name.replace(/\.[^.]+$/, ''));
      onTaskCreated(task_id);
    } catch (e: any) {
      setError(e.message ?? 'Upload failed');
    } finally {
      setUploading(false);
    }
  }, [onTaskCreated]);

  const onDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  }, [handleFile]);

  return (
    <div className="upload-panel">
      <div
        className={`drop-zone ${dragging ? 'dragging' : ''} ${uploading ? 'uploading' : ''}`}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        onClick={() => !uploading && inputRef.current?.click()}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".mp3,.wav,.flac,.aiff,.ogg,.m4a"
          style={{ display: 'none' }}
          onChange={(e) => { const f = e.target.files?.[0]; if (f) handleFile(f); }}
        />
        <div className="drop-icon">🥁</div>
        {uploading ? (
          <p>Uploading…</p>
        ) : (
          <>
            <p className="drop-title">Drop your audio file here</p>
            <p className="drop-sub">MP3 · WAV · FLAC · AIFF · OGG · M4A</p>
            <button className="btn-primary" type="button">Choose file</button>
          </>
        )}
        {error && <p className="error-msg">{error}</p>}
      </div>
    </div>
  );
};

import { useEffect, useRef, useState } from 'react';
import { openProgressSocket } from '../services/api';
import type { ProgressMessage, PipelineStage } from '../types/drum';

interface UseWebSocketResult {
  stage: PipelineStage;
  progress: number;
  message: string;
  latest: ProgressMessage | null;
}

export function useProgressSocket(
  taskId: string | null,
  onDone: (msg: ProgressMessage) => void,
): UseWebSocketResult {
  const [stage, setStage] = useState<PipelineStage>('idle');
  const [progress, setProgress] = useState(0);
  const [message, setMessage] = useState('');
  const [latest, setLatest] = useState<ProgressMessage | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    if (!taskId) return;

    setStage('queued');
    setProgress(0);
    setMessage('Waiting for worker...');

    const ws = openProgressSocket(
      taskId,
      (msg) => {
        setStage(msg.stage);
        setProgress(msg.progress);
        setMessage(msg.message);
        setLatest(msg);
        if (msg.stage === 'done') {
          onDone(msg);
          ws.close();
        }
      },
      () => {
        setStage('error');
        setMessage('WebSocket connection failed.');
      },
    );

    wsRef.current = ws;
    return () => {
      ws.close();
    };
  }, [taskId, onDone]);

  return { stage, progress, message, latest };
}

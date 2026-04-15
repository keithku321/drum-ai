import { useCallback, useEffect, useRef, useState } from 'react';
import type { DrumScore } from '../types/drum';

// Tone.js is loaded via CDN script tag in index.html
declare const Tone: any;

// Drum sample URLs (free Salamander samples hosted on a public CDN)
const SAMPLE_URLS: Record<string, string> = {
  kick:       'https://cdn.jsdelivr.net/gh/gleitz/midi-js-soundfonts@gh-pages/FluidR3_GM/percussion/Acoustic_Bass_Drum-mp3/0036.mp3',
  snare:      'https://cdn.jsdelivr.net/gh/gleitz/midi-js-soundfonts@gh-pages/FluidR3_GM/percussion/Acoustic_Snare-mp3/0038.mp3',
  hihat:      'https://cdn.jsdelivr.net/gh/gleitz/midi-js-soundfonts@gh-pages/FluidR3_GM/percussion/Closed_Hi-Hat-mp3/0042.mp3',
  hihat_open: 'https://cdn.jsdelivr.net/gh/gleitz/midi-js-soundfonts@gh-pages/FluidR3_GM/percussion/Open_Hi-Hat-mp3/0046.mp3',
  crash:      'https://cdn.jsdelivr.net/gh/gleitz/midi-js-soundfonts@gh-pages/FluidR3_GM/percussion/Crash_Cymbal_1-mp3/0049.mp3',
  ride:       'https://cdn.jsdelivr.net/gh/gleitz/midi-js-soundfonts@gh-pages/FluidR3_GM/percussion/Ride_Cymbal_1-mp3/0051.mp3',
};

export function usePlayback(score: DrumScore | null) {
  const samplerRef    = useRef<any>(null);
  const partRef       = useRef<any>(null);
  const [ready,       setReady]    = useState(false);
  const [playing,     setPlaying]  = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const rafRef = useRef<number>(0);

  // Load samples whenever score changes
  useEffect(() => {
    if (!score || typeof Tone === 'undefined') return;

    setReady(false);
    setPlaying(false);

    // Dispose previous part
    if (partRef.current) { partRef.current.dispose(); partRef.current = null; }

    // Build Tone.Players (one buffer per drum instrument)
    const players = new Tone.Players(SAMPLE_URLS, {
      onload: () => {
        // Build a Tone.Part with all events
        const toneEvents = score.events.map((ev) => ({
          time:       ev.time_sec,
          instrument: ev.instrument,
          velocity:   ev.velocity / 127,
        }));

        const part = new Tone.Part((time: number, ev: any) => {
          const p = players.player(ev.instrument);
          if (p) {
            p.volume.value = Tone.gainToDb(ev.velocity);
            p.start(time);
          }
        }, toneEvents);

        part.loop = false;
        partRef.current = part;
        setReady(true);
      },
    }).toDestination();

    samplerRef.current = players;

    return () => {
      Tone.Transport.stop();
      Tone.Transport.cancel();
      if (partRef.current) partRef.current.dispose();
      players.dispose();
    };
  }, [score]);

  // RAF loop to update currentTime
  const tick = useCallback(() => {
    setCurrentTime(Tone.Transport.seconds);
    rafRef.current = requestAnimationFrame(tick);
  }, []);

  const play = useCallback(async () => {
    if (!ready || !partRef.current) return;
    await Tone.start();
    Tone.Transport.stop();
    Tone.Transport.cancel();
    Tone.Transport.bpm.value = score!.meta.bpm;
    Tone.Transport.seconds = 0;
    partRef.current.start(0);
    Tone.Transport.start();
    setPlaying(true);
    rafRef.current = requestAnimationFrame(tick);
  }, [ready, score, tick]);

  const stop = useCallback(() => {
    Tone.Transport.stop();
    Tone.Transport.cancel();
    cancelAnimationFrame(rafRef.current);
    setPlaying(false);
    setCurrentTime(0);
  }, []);

  const pause = useCallback(() => {
    Tone.Transport.pause();
    cancelAnimationFrame(rafRef.current);
    setPlaying(false);
  }, []);

  // Preview a single hit
  const previewHit = useCallback(async (instrument: string, velocity = 100) => {
    if (!samplerRef.current) return;
    await Tone.start();
    const p = samplerRef.current.player(instrument);
    if (p) {
      p.volume.value = Tone.gainToDb(velocity / 127);
      p.start();
    }
  }, []);

  return { ready, playing, currentTime, play, stop, pause, previewHit };
}

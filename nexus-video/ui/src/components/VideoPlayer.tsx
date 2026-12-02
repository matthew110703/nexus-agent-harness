import { useEffect, useRef, useState } from "react";
import { Maximize2, Pause, Play, Volume2, VolumeX } from "lucide-react";

interface VideoPlayerProps {
  src: string;
  poster?: string | null;
}

function formatTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export function VideoPlayer({ src, poster }: VideoPlayerProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [playing, setPlaying] = useState(false);
  const [muted, setMuted] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);

  useEffect(() => {
    setPlaying(false);
    setCurrentTime(0);
    setDuration(0);
  }, [src]);

  const togglePlay = () => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) {
      void v.play();
    } else {
      v.pause();
    }
  };

  const toggleMute = () => {
    const v = videoRef.current;
    if (!v) return;
    v.muted = !v.muted;
    setMuted(v.muted);
  };

  const handleFullscreen = () => {
    const v = videoRef.current;
    if (!v) return;
    if (document.fullscreenElement) {
      void document.exitFullscreen();
    } else if (v.requestFullscreen) {
      void v.requestFullscreen();
    }
  };

  return (
    <div className="preview-frame">
      <video
        ref={videoRef}
        key={src}
        src={src}
        poster={poster ?? undefined}
        className="preview-video"
        playsInline
        loop
        onClick={togglePlay}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
        onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 0)}
      />

      <div className="player-controls">
        <button
          type="button"
          className="btn btn-ghost btn-sm"
          onClick={togglePlay}
          aria-label={playing ? "Pause video" : "Play video"}
        >
          {playing ? <Pause size={14} /> : <Play size={14} />}
        </button>

        <span className="mono" style={{ color: "var(--text-secondary)", minWidth: 74 }}>
          {formatTime(currentTime)} / {formatTime(duration)}
        </span>

        <input
          type="range"
          className="scrubber"
          aria-label="Timeline scrubber"
          min={0}
          max={duration || 0}
          step={0.05}
          value={currentTime}
          onChange={(e) => {
            const next = Number(e.target.value);
            if (videoRef.current) {
              videoRef.current.currentTime = next;
            }
            setCurrentTime(next);
          }}
        />

        <button
          type="button"
          className="btn btn-ghost btn-sm"
          onClick={toggleMute}
          aria-label={muted ? "Unmute" : "Mute"}
        >
          {muted ? <VolumeX size={14} /> : <Volume2 size={14} />}
        </button>

        <button
          type="button"
          className="btn btn-ghost btn-sm"
          onClick={handleFullscreen}
          aria-label="Toggle fullscreen"
        >
          <Maximize2 size={14} />
        </button>
      </div>
    </div>
  );
}

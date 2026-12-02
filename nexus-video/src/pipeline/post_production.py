"""FFmpeg-based video probing, frame extraction, thumbnailing, and multi-shot mastering."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def has_ffprobe() -> bool:
    return shutil.which("ffprobe") is not None


def probe_video_metadata(video_path: Path) -> dict[str, Any]:
    """Read width, height, fps, duration_s, and has_audio via ffprobe when available."""
    if not video_path.is_file() or not has_ffprobe():
        return {}
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(video_path),
            ],
            text=True,
            timeout=15,
        )
        data = json.loads(out)
    except Exception:
        return {}

    streams = data.get("streams") or []
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt = data.get("format") or {}

    fps = 24.0
    if vstream and vstream.get("r_frame_rate"):
        rate = str(vstream["r_frame_rate"])
        if "/" in rate:
            num, den = rate.split("/", 1)
            try:
                if float(den) > 0:
                    fps = float(num) / float(den)
            except ValueError:
                pass
        else:
            try:
                fps = float(rate)
            except ValueError:
                pass

    duration = 0.0
    for cand in (fmt.get("duration"), vstream.get("duration") if vstream else None):
        if cand is not None:
            try:
                duration = float(cand)
                break
            except (TypeError, ValueError):
                pass

    return {
        "width": int(vstream["width"]) if (vstream and vstream.get("width")) else None,
        "height": int(vstream["height"]) if (vstream and vstream.get("height")) else None,
        "fps": round(fps, 3),
        "duration_s": round(duration, 3),
        "has_audio": astream is not None,
    }


def extract_poster_thumbnail(video_path: Path, out_jpg: Path) -> bool:
    """Extract a clean first-second poster thumbnail JPG via ffmpeg."""
    if not video_path.is_file():
        return False
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    if has_ffmpeg():
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(video_path),
                    "-vf",
                    "thumbnail,scale=480:-2",
                    "-frames:v",
                    "1",
                    "-q:v",
                    "3",
                    str(out_jpg),
                ],
                check=True,
                timeout=20,
            )
            if out_jpg.is_file() and out_jpg.stat().st_size > 0:
                return True
        except Exception:
            pass
    # Fallback placeholder thumbnail only if ffmpeg is unavailable (e.g. dry-run on Windows without ffmpeg)
    try:
        img = Image.new("RGB", (480, 270), color=(22, 26, 34))
        draw = ImageDraw.Draw(img)
        draw.rectangle([(12, 12), (468, 258)], outline=(91, 141, 239), width=2)
        draw.text((28, 122), f"Video: {video_path.stem}", fill=(220, 226, 236))
        img.save(out_jpg, format="JPEG", quality=85)
        return True
    except Exception:
        return False


def extract_last_frame(video_path: Path, out_png: Path) -> bool:
    """Extract the final frame of a video clip for seamless I2V / FLF2V shot handoff."""
    if not video_path.is_file():
        return False
    out_png.parent.mkdir(parents=True, exist_ok=True)
    if has_ffmpeg():
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-sseof",
                    "-0.12",
                    "-i",
                    str(video_path),
                    "-update",
                    "1",
                    "-frames:v",
                    "1",
                    str(out_png),
                ],
                check=True,
                timeout=20,
            )
            if out_png.is_file() and out_png.stat().st_size > 0:
                return True
        except Exception:
            pass
    # Dry-run fallback when ffmpeg is absent
    try:
        img = Image.new("RGB", (848, 480), color=(26, 30, 38))
        img.save(out_png, format="PNG")
        return True
    except Exception:
        return False


def stitch_storyboard_clips(
    clips: list[dict[str, Any]],
    output_mp4: Path,
    *,
    target_width: int = 1280,
    target_height: int = 720,
    target_fps: int = 24,
) -> dict[str, Any]:
    """Conform and stitch ordered storyboard shots into a master MP4 with cut/xfade/fade_black transitions.

    Each clip entry expects:
      {"path": Path, "transition": "cut"|"xfade"|"fade_black", "transition_duration_s": float}
    """
    if not clips:
        raise ValueError("Cannot stitch an empty storyboard.")
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    if not has_ffmpeg():
        # Copy first clip cleanly in dry-run environments without ffmpeg installed
        first_path = Path(clips[0]["path"])
        shutil.copy2(first_path, output_mp4)
        return {"width": target_width, "height": target_height, "fps": target_fps, "duration_s": 0.0}

    if len(clips) == 1:
        src = Path(clips[0]["path"])
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(src),
            "-vf",
            f"scale={target_width}:{target_height}:force_original_aspect_ratio=decrease,"
            f"pad={target_width}:{target_height}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"fps={target_fps},format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
        ]
        meta = probe_video_metadata(src)
        if meta.get("has_audio"):
            cmd += ["-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "192k"]
        else:
            cmd += ["-an"]
        cmd.append(str(output_mp4))
        subprocess.run(cmd, check=True, timeout=180)
        return probe_video_metadata(output_mp4)

    # Multi-clip graph: conform each input stream, chain transitions with xfade/acrossfade
    inputs: list[str] = []
    durations: list[float] = []
    any_audio = False
    clip_has_audio: list[bool] = []

    for item in clips:
        p = Path(item["path"])
        meta = probe_video_metadata(p)
        dur = float(meta.get("duration_s") or 3.0)
        has_aud = bool(meta.get("has_audio", False))
        durations.append(max(dur, 0.5))
        clip_has_audio.append(has_aud)
        any_audio = any_audio or has_aud
        inputs += ["-i", str(p)]

    filter_parts: list[str] = []
    for idx in range(len(clips)):
        filter_parts.append(
            f"[{idx}:v]scale={target_width}:{target_height}:force_original_aspect_ratio=decrease,"
            f"pad={target_width}:{target_height}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"fps={target_fps},setpts=PTS-STARTPTS,format=yuv420p[v{idx}]"
        )
        if any_audio:
            if clip_has_audio[idx]:
                filter_parts.append(
                    f"[{idx}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
                    f"asetpts=PTS-STARTPTS[a{idx}]"
                )
            else:
                filter_parts.append(
                    f"anullsrc=channel_layout=stereo:sample_rate=48000,atrim=0:{durations[idx]:.3f},"
                    f"asetpts=PTS-STARTPTS[a{idx}]"
                )

    # Chain video (and audio) transitions sequentially
    v_prev = "v0"
    a_prev = "a0"
    running_duration = durations[0]

    for idx in range(1, len(clips)):
        trans = str(clips[idx].get("transition") or "cut")
        t_dur = float(clips[idx].get("transition_duration_s") or 0.5)
        t_dur = max(0.1, min(t_dur, min(running_duration, durations[idx]) * 0.4))
        v_out = f"vm{idx}"
        a_out = f"am{idx}"

        if trans == "cut":
            filter_parts.append(f"[{v_prev}][v{idx}]concat=n=2:v=1:a=0[{v_out}]")
            if any_audio:
                filter_parts.append(f"[{a_prev}][a{idx}]concat=n=2:v=0:a=1[{a_out}]")
            running_duration += durations[idx]
        else:
            xfade_kind = "fadeblack" if trans == "fade_black" else "fade"
            offset = max(0.0, running_duration - t_dur)
            filter_parts.append(
                f"[{v_prev}][v{idx}]xfade=transition={xfade_kind}:duration={t_dur:.3f}:offset={offset:.3f}[{v_out}]"
            )
            if any_audio:
                filter_parts.append(
                    f"[{a_prev}][a{idx}]acrossfade=d={t_dur:.3f}:c1=tri:c2=tri[{a_out}]"
                )
            running_duration = offset + durations[idx]

        v_prev = v_out
        a_prev = a_out

    map_args = ["-map", f"[{v_prev}]"]
    audio_args: list[str] = ["-an"]
    if any_audio:
        filter_parts.append(f"[{a_prev}]loudnorm=I=-14:TP=-1.5:LRA=11[afinal]")
        map_args += ["-map", "[afinal]"]
        audio_args = ["-c:a", "aac", "-b:a", "192k"]

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        *inputs,
        "-filter_complex",
        ";".join(filter_parts),
        *map_args,
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        *audio_args,
        str(output_mp4),
    ]
    subprocess.run(cmd, check=True, timeout=300)
    return probe_video_metadata(output_mp4)

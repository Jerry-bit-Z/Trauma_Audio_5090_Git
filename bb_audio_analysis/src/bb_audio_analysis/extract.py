"""Extract the audio track of a video file (requires the `extract` extra: moviepy)."""
import argparse
from pathlib import Path


def extract_audio(video_path, out_path=None):
    """Write the audio of `video_path` to `out_path` (default: same name, .mp3).
    The output format follows the extension of `out_path`. Returns the output path."""
    from moviepy import VideoFileClip

    video_path = Path(video_path)
    out_path = Path(out_path) if out_path else video_path.with_suffix(".mp3")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with VideoFileClip(str(video_path)) as video:
        video.audio.write_audiofile(str(out_path))
    return out_path


def main(argv=None):
    p = argparse.ArgumentParser(description="Extract the audio track from a video file.")
    p.add_argument("video", help="input video (e.g. .mp4)")
    p.add_argument("-o", "--output", help="output audio file (default: <video>.mp3)")
    args = p.parse_args(argv)
    print(extract_audio(args.video, args.output))


if __name__ == "__main__":
    main()

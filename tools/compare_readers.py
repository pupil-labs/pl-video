"""Compare every frame of pl-video's readers and pupil_labs.video_reader's.

Video frames are compared in order; audio frames in order and, from the new
reader, also in a shuffled order against pl-video's in order, all four fields:
every frame, or 10,000 random ones on a long video.

Prints each mismatch by video, field and frames, and exits 1 if there is any.
"""

import argparse
import sys
import warnings
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import numpy as np

from pupil_labs.video import Reader as OldReader
from pupil_labs.video_reader import AudioReader, VideoReader

TEST_DATA = Path(__file__).parent.parent / "tests/data"
RECORDINGS = Path("/mnt/data/recordings")
NEON2 = RECORDINGS / "Neon 2/Markers/2026-11-25_14-09-35-520b2245"
VIDEOS = [
    RECORDINGS / "supermarket-no-audio/Neon Scene Camera v1 ps1.mp4",
    RECORDINGS / "supermarket-no-audio/Neon Sensor Module v1 ps1.mp4",
    RECORDINGS / "long/long-test/Neon Scene Camera v1 ps1.mp4",
    RECORDINGS / "long/long-test/Neon Sensor Module v1 ps1.mp4",
    NEON2 / "Neon2 Scene Camera ps1.mp4",
    NEON2 / "Neon2 Front IR Camera ps1.mp4",
    *sorted(TEST_DATA.glob("*.mp4")),
    *sorted(TEST_DATA.glob("multi-part/*.mp4")),
]
FIELDS = ["length", "index", "time", "pts", "bgr", "rgb", "gray"]
AUDIO_FIELDS = [
    "audio length",
    "audio index",
    "audio time",
    "audio pts",
    "audio samples",
]
SHUFFLED = "audio, shuffled"
SHUFFLED_COUNT = 10_000


def compare(path: Path) -> dict[str, list[int]]:
    warnings.simplefilter("ignore")
    av.logging.set_level(av.logging.PANIC)
    old, new = OldReader(path), VideoReader(path)
    mismatches: dict[str, list[int]] = {field: [] for field in FIELDS}
    if len(old) != len(new):
        mismatches["length"].append(len(new))
    for position, (a, b) in enumerate(zip(old, new, strict=False)):
        for field in ("index", "time", "pts"):
            if getattr(a, field) != getattr(b, field):
                mismatches[field].append(position)
        for field in ("bgr", "rgb", "gray"):
            if not np.array_equal(getattr(a, field), getattr(b, field)):
                mismatches[field].append(position)
    with av.open(path) as container:
        has_audio = bool(container.streams.audio)
    if has_audio:
        mismatches |= compare_audio(path)
    return {field: frames for field, frames in mismatches.items() if frames}


def compare_audio(path: Path) -> dict[str, list[int]]:
    old, new = OldReader(path, "audio"), AudioReader(path)
    mismatches: dict[str, list[int]] = {f: [] for f in [*AUDIO_FIELDS, SHUFFLED]}
    if len(old) != len(new):
        mismatches["audio length"].append(len(new))
    expected = []
    for position, (a, b) in enumerate(zip(old, new, strict=False)):
        for field in ("index", "time", "pts"):
            if getattr(a, field) != getattr(b, field):
                mismatches[f"audio {field}"].append(position)
        samples = a.av_frame.to_ndarray()
        expected.append((a.index, a.time, a.pts, samples))
        if not np.array_equal(samples, b.samples):
            mismatches["audio samples"].append(position)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(expected))[:SHUFFLED_COUNT]
    for index, frame in zip(order, new[order], strict=True):
        *fields, samples = expected[index]
        if fields != [frame.index, frame.time, frame.pts] or not np.array_equal(
            samples, frame.samples
        ):
            mismatches[SHUFFLED].append(int(index))
    mismatches[SHUFFLED].sort()
    return mismatches


def spans(frames: list[int]) -> Iterator[str]:
    start = previous = frames[0]
    for frame in [*frames[1:], None]:
        if frame is not None and frame == previous + 1:
            previous = frame
            continue
        yield str(start) if start == previous else f"{start}-{previous}"
        if frame is not None:
            start = previous = frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="*", type=Path, default=VIDEOS)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    clean = True
    with ProcessPoolExecutor(args.jobs) as pool:
        for path, mismatches in zip(
            args.videos, pool.map(compare, args.videos), strict=True
        ):
            clean = clean and not mismatches
            print(f"{'MISMATCH' if mismatches else 'identical'}  {path}", flush=True)
            for field, frames in mismatches.items():
                print(f"    {field}: frames {', '.join(spans(frames))}")
    sys.exit(0 if clean else 1)


if __name__ == "__main__":
    main()

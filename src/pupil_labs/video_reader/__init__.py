"""Video and audio readers indexed like numpy arrays."""

from pupil_labs.video_reader._mp4 import frame_count
from pupil_labs.video_reader.audio import AudioReader
from pupil_labs.video_reader.frame import AudioFrame, VideoFrame
from pupil_labs.video_reader.reader import Selection, VideoReader

__all__ = [
    "AudioFrame",
    "AudioReader",
    "Selection",
    "VideoFrame",
    "VideoReader",
    "frame_count",
]

import os
from collections.abc import Iterator
from functools import cached_property
from os import PathLike
from types import TracebackType
from typing import Self, overload

import av
import numpy as np
import numpy.typing as npt
from av.audio.stream import AudioStream

from pupil_labs.video_reader._mp4 import shown_times
from pupil_labs.video_reader.frame import AudioFrame
from pupil_labs.video_reader.reader import (
    FrameKey,
    Selection,
    SelectionKey,
    _read_timestamps,
    _select,
)


class AudioReader:
    """Frames of the first audio stream of an MP4 file, indexed like a numpy array.

    `audio[i]` decodes one frame, after the one before it: frames overlap, so a
    frame decoded alone would differ from the same frame read in order. Asking for
    the frame after the last one continues without a seek. A slice, a Boolean mask
    or an array of indices returns a `Selection`, which decodes nothing until a
    frame is asked for.
    """

    def __init__(self, source: str | PathLike[str]) -> None:
        self._source = source
        self._container = av.open(source, "r")
        self._stream = self._container.streams.audio[0]
        for stream in self._container.streams:
            if stream is not self._stream:
                stream.discard = av.stream.Discard.all  # or demuxing reads them
        self._entries = self._stream.index_entries
        tb = self._stream.time_base
        assert tb is not None
        self._tb_num, self._tb_den = tb.numerator, tb.denominator
        self._packets: Iterator[av.Packet[AudioStream]] = self._container.demux(
            self._stream
        )
        self._codec = self._new_codec()
        self._next = 0

    def __len__(self) -> int:
        return len(self._entries)

    @overload
    def __getitem__(self, key: FrameKey) -> AudioFrame: ...
    @overload
    def __getitem__(self, key: SelectionKey) -> Selection[AudioFrame]: ...
    def __getitem__(
        self, key: FrameKey | SelectionKey
    ) -> AudioFrame | Selection[AudioFrame]:
        selected = _select(len(self), key)
        if isinstance(selected, int):
            return self._frame(selected)
        return Selection(self._frame, self._frames, selected)

    def __iter__(self) -> Iterator[AudioFrame]:
        return iter(self[:])

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._container.close()

    @property
    def rate(self) -> int:
        """Samples per second."""
        return self._stream.rate

    @property
    def channels(self) -> int:
        return self._stream.channels

    @cached_property
    def timestamps(self) -> npt.NDArray[np.float64]:
        """Each frame's pts in seconds."""
        if not os.path.isfile(self._source):
            pts = np.array([entry.timestamp for entry in self._entries], np.float64)
            return pts * self._tb_num / self._tb_den
        times = shown_times(self._source, b"soun")
        if times is None or len(times) != len(self):
            return _read_timestamps(self._source, "audio")
        return times

    def _frames(self, indices: list[int]) -> Iterator[AudioFrame]:
        return map(self._frame, indices)

    def _frame(self, index: int) -> AudioFrame:
        if index != self._next:
            self._seek(max(index - 1, 0))
        while True:
            frame = self._decode_next()
            if frame.index == index:
                return frame

    def _seek(self, index: int) -> None:
        self._container.seek(self._entries[index].timestamp, stream=self._stream)
        self._packets = self._container.demux(self._stream)
        self._codec = self._new_codec()
        self._next = index

    def _new_codec(self) -> av.AudioCodecContext:
        # A flushed decoder keeps state that a new one doesn't have at frame 0.
        stream_codec = self._stream.codec_context
        codec = av.CodecContext.create(stream_codec.name, "r")
        codec.extradata = stream_codec.extradata
        assert isinstance(codec, av.AudioCodecContext)
        return codec

    def _decode_next(self) -> AudioFrame:
        index, self._next = self._next, self._next + 1
        [decoded] = self._codec.decode(next(self._packets))
        pts = self._entries[index].timestamp
        time = float(pts) * self._tb_num / self._tb_den
        samples = decoded.to_ndarray().astype(np.float32, copy=False)
        return AudioFrame(index, time, pts, samples)

from collections.abc import Iterator
from functools import cached_property
from os import PathLike

import av
import numpy as np
import numpy.typing as npt
from av.audio.stream import AudioStream

from pupil_labs.video_reader.frame import AudioFrame
from pupil_labs.video_reader.reader import _Reader, _timestamps

# A seek costs about as much as decoding this many frames in order.
DECODE_ON = 12


class AudioReader(_Reader[AudioFrame]):
    """Frames of the first audio stream of an MP4 file, indexed like a numpy array.

    `audio[i]` returns the samples reading in order gives; a frame shortly after the
    last one asked for continues without a seek. A slice, a Boolean mask or an array of
    indices returns a `Selection`, which decodes nothing until a frame is asked for.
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
        return _timestamps(self._source, "audio", self._stream)

    def _frames(self, indices: list[int]) -> Iterator[AudioFrame]:
        return map(self._frame, indices)

    def _frame(self, index: int) -> AudioFrame:
        if not self._next <= index <= self._next + DECODE_ON:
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

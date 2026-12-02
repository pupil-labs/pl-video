import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from functools import cached_property
from os import PathLike
from types import EllipsisType, TracebackType
from typing import Any, Literal, Self, overload

import av
import numpy as np
import numpy.typing as npt
from av.audio.stream import AudioStream
from av.video.stream import VideoStream

from pupil_labs.video_reader._decoder import Decoder
from pupil_labs.video_reader._mp4 import composition_offsets, shown_times
from pupil_labs.video_reader._parallel import Job, frames_in_order
from pupil_labs.video_reader.frame import VideoFrame

type FrameKey = int | np.integer[Any]
type SelectionKey = (
    slice
    | Sequence[int | np.integer[Any]]
    | Sequence[bool | np.bool_]
    | npt.NDArray[np.integer[Any]]
    | npt.NDArray[np.bool_]
)


class _Reader[F](ABC):
    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def _frame(self, index: int) -> F: ...

    @abstractmethod
    def _frames(self, indices: list[int]) -> Iterator[F]: ...

    @overload
    def __getitem__(self, key: FrameKey) -> F: ...
    @overload
    def __getitem__(self, key: SelectionKey) -> "Selection[F]": ...
    def __getitem__(self, key: FrameKey | SelectionKey) -> "F | Selection[F]":
        selected = _select(len(self), key)
        if isinstance(selected, int):
            return self._frame(selected)
        return Selection(self._frame, self._frames, selected)

    def __iter__(self) -> Iterator[F]:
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


class VideoReader(_Reader[VideoFrame]):
    """Frames of the first video stream of a video file, indexed like a numpy array.

    `reader[i]` decodes one frame. A slice, a Boolean mask or an array of indices
    returns a `Selection`, which decodes nothing until a frame is asked for. A frame
    the decoder drops is filled in with the next frame of its keyframe group, or the
    previous one at the group's end.
    """

    def __init__(self, source: str | PathLike[str]) -> None:
        self._source = source
        self._decoder = Decoder(source)
        self._length = len(self._decoder)
        self._cache: dict[int, VideoFrame] = {}
        self._cached_group = (0, 0)
        self._previous = -1

    def __len__(self) -> int:
        return self._length

    def close(self) -> None:
        self._cache.clear()
        self._decoder.close()

    @property
    def width(self) -> int:
        return self._decoder.width

    @property
    def height(self) -> int:
        return self._decoder.height

    @cached_property
    def timestamps(self) -> npt.NDArray[np.float64]:
        """Each frame's pts in seconds."""
        listed = self._decoder.listed_times()
        if listed is not None:
            return listed
        return _timestamps(self._source, "video", self._decoder.stream)

    @property
    def rate(self) -> float:
        """Average frame rate in Hz."""
        return self._decoder.average_rate

    @property
    def duration(self) -> float:
        """Duration in seconds, including the last frame's."""
        return self._decoder.duration

    def _frame(self, index: int) -> VideoFrame:
        previous, self._previous = self._previous, index
        frame = self._cache.get(index)
        if frame is not None:
            return frame
        decoder = self._decoder
        start, stop = self._cached_group
        if not start <= index < stop:
            start, stop = decoder.group_of(index)
            self._cache = {i: f for i, f in self._cache.items() if start <= i < stop}
            self._cached_group = start, stop
        stepping_back = 0 < previous - index < stop - start
        keep_from = start if stepping_back else index
        if not decoder.produces(index):
            decoder.seek(start)
        while frame is None:
            for produced in decoder.step():
                if produced.index >= keep_from:
                    self._cache[produced.index] = produced
            frame = self._cache.get(index)
        return frame

    def _frames(self, indices: list[int]) -> Iterator[VideoFrame]:
        return frames_in_order(
            self._decoder,
            self._decoder.sibling,
            self._jobs(indices),
        )

    def _jobs(self, indices: list[int]) -> Iterator[Job]:
        start = stop = 0
        targets: list[int] = []
        for index in indices:
            if not start <= index < stop:
                if targets:
                    yield Job(start, targets)
                    targets = []
                start, stop = self._decoder.group_of(index)
            targets.append(index)
        if targets:
            yield Job(start, targets)


class Selection[T](Sequence[T]):
    """Frames picked from a reader, in the order the key picked them.

    The indices are fixed and checked when the selection is made; frames are
    decoded as they are asked for.
    """

    def __init__(
        self,
        frame_at: Callable[[int], T],
        frames_at: Callable[[list[int]], Iterator[T]],
        indices: npt.NDArray[np.intp],
    ) -> None:
        self._frame_at = frame_at
        self._frames_at = frames_at
        self._indices = indices

    def __len__(self) -> int:
        return len(self._indices)

    @overload
    def __getitem__(self, key: FrameKey) -> T: ...
    @overload
    def __getitem__(self, key: SelectionKey) -> "Selection[T]": ...
    def __getitem__(self, key: FrameKey | SelectionKey) -> "T | Selection[T]":
        selected = _select(len(self._indices), key)
        if isinstance(selected, int):
            return self._frame_at(int(self._indices[selected]))
        return Selection(self._frame_at, self._frames_at, self._indices[selected])

    def __iter__(self) -> Iterator[T]:
        return self._frames_at(self._indices.tolist())

    def __repr__(self) -> str:
        return f"Selection({len(self)} frames)"


def _select(length: int, key: FrameKey | SelectionKey) -> int | npt.NDArray[np.intp]:
    if isinstance(key, bool | np.bool_ | tuple | EllipsisType) or (
        isinstance(key, np.ndarray) and key.ndim == 0
    ):
        raise TypeError(f"{key!r} does not select frames")
    if isinstance(key, int | np.integer):
        index = int(key)
        if not -length <= index < length:
            raise IndexError(
                f"index {index} is out of bounds for axis 0 with size {length}"
            )
        return index % length
    # numpy checks the key and raises its own errors on an array that takes no
    # memory; numpy's stubs take no sequence that mixes Python and numpy integers.
    numpy_key: Any = key
    if np.broadcast_to(np.intp(0), length)[numpy_key].ndim != 1:
        raise IndexError(f"{key!r} is not a one-dimensional key")
    if isinstance(key, slice):
        picked = range(*key.indices(length))
        step = picked.step if len(picked) > 1 else 0
        return picked.start + step * np.arange(len(picked))
    array = np.asarray(key)
    if array.dtype == np.bool_:
        return np.flatnonzero(array)
    return array.astype(np.intp, copy=False) % length


def _timestamps(
    source: str | PathLike[str],
    kind: Literal["video", "audio"],
    stream: VideoStream | AudioStream,
) -> npt.NDArray[np.float64]:
    entries = stream.index_entries
    local = os.path.isfile(source)
    if local:
        times = shown_times(source, kind)
        if times is not None and len(times) == len(entries):
            return times
    offsets: npt.NDArray[np.int64] | int = 0
    if local or (isinstance(stream, VideoStream) and stream.codec_context.has_b_frames):
        try:
            offsets = composition_offsets(source, kind)
        except ValueError:
            return _read_timestamps(source, kind)
        if len(offsets) != len(entries):
            return _read_timestamps(source, kind)
    # FFmpeg's index holds decode times with the edit list applied. A URL without
    # B-frames is taken to have no composition offsets, as Neon writes it.
    dts = np.array([entry.timestamp for entry in entries], np.int64)
    pts = np.sort(dts + offsets).astype(np.float64)
    assert stream.time_base is not None
    return pts * stream.time_base.numerator / stream.time_base.denominator


def _read_timestamps(
    source: str | PathLike[str], kind: Literal["video", "audio"]
) -> npt.NDArray[np.float64]:
    with av.open(source, "r") as container:
        streams = container.streams
        stream = streams.audio[0] if kind == "audio" else streams.video[0]
        assert stream.time_base is not None
        pts = [p.pts for p in container.demux(stream) if p.pts is not None]
        time_base = stream.time_base
    seconds = np.sort(np.array(pts, dtype=np.float64)) * time_base.numerator
    return seconds / time_base.denominator

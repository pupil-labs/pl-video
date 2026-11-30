import os
import struct
from os import PathLike
from typing import BinaryIO, Literal

import fsspec  # type: ignore[import-untyped]
import numpy as np
import numpy.typing as npt

type _Span = tuple[int, int]


def shown_times(
    source: str | PathLike[str], handler: bytes
) -> npt.NDArray[np.float64] | None:
    """Each frame's shown time in seconds, from the tables of the first track
    with this handler: `b"vide"` for video, `b"soun"` for audio.

    None when the track has an edit list or composition offsets, which make its
    shown times differ from its decode times.
    """
    with _open(source) as file:
        found = _track(file, handler)
        if found is None:
            return None
        track, mdia, stbl = found
        if b"edts" in track or b"ctts" in stbl:
            return None
        return _decode_times(file, stbl[b"stts"]) / _timescale(file, mdia[b"mdhd"])


def frame_count(
    source: str | PathLike[str], kind: Literal["video", "audio"]
) -> int | None:
    """How many frames the first video or audio track holds, read from the MP4's
    sample table without decoding; None when it has no such track. A fragmented
    MP4 keeps its frames outside that table and counts 0. Raises ValueError when
    the file's tables can't be read."""
    with _open(source) as file:
        try:
            found = _track(file, b"vide" if kind == "video" else b"soun")
            if found is None:
                return None
            (count,) = struct.unpack(">I", _read(file, found[2][b"stsz"], 8, 4))
        except (KeyError, struct.error) as error:
            raise ValueError(f"{source}: unreadable MP4 tables") from error
        return int(count)


type _Boxes = dict[bytes, _Span]


def _track(file: BinaryIO, handler: bytes) -> tuple[_Boxes, _Boxes, _Boxes] | None:
    """The boxes of the first track with this handler: its trak, mdia and stbl."""
    moov = dict(_boxes(file, (0, file.seek(0, os.SEEK_END))))[b"moov"]
    for kind, trak in _boxes(file, moov):
        if kind != b"trak":
            continue
        track = dict(_boxes(file, trak))
        mdia = dict(_boxes(file, track[b"mdia"]))
        if _read(file, mdia[b"hdlr"], 8, 4) != handler:
            continue
        stbl = dict(_boxes(file, dict(_boxes(file, mdia[b"minf"]))[b"stbl"]))
        return track, mdia, stbl
    return None


def _open(source: str | PathLike[str]) -> BinaryIO:
    # fsspec.open would take a "::" in a path or an IPv6 URL for a chain of filesystems.
    if str(source).startswith(("http://", "https://")):
        file: BinaryIO = fsspec.filesystem("http").open(
            str(source), "rb", block_size=1 << 16
        )
        return file
    return open(source, "rb")


def _boxes(file: BinaryIO, span: _Span) -> list[tuple[bytes, _Span]]:
    boxes = []
    position, end = span
    while position + 8 <= end:
        file.seek(position)
        size, kind = struct.unpack(">I4s", file.read(8))
        header = 8
        if size == 1:
            (size,) = struct.unpack(">Q", file.read(8))
            header = 16
        elif size == 0:
            size = end - position
        boxes.append((kind, (position + header, position + size)))
        position += size
    return boxes


def _read(file: BinaryIO, span: _Span, offset: int, length: int) -> bytes:
    file.seek(span[0] + offset)
    return file.read(length)


def _timescale(file: BinaryIO, mdhd: _Span) -> int:
    version = _read(file, mdhd, 0, 1)[0]
    (timescale,) = struct.unpack(">I", _read(file, mdhd, 20 if version else 12, 4))
    return int(timescale)


def _decode_times(file: BinaryIO, stts: _Span) -> npt.NDArray[np.float64]:
    (count,) = struct.unpack(">I", _read(file, stts, 4, 4))
    runs = np.frombuffer(_read(file, stts, 8, 8 * count), dtype=">u4").reshape(-1, 2)
    durations = np.repeat(runs[:, 1].astype(np.int64), runs[:, 0])
    return (np.cumsum(durations) - durations).astype(np.float64)

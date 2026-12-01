import os
import struct
from os import PathLike
from typing import BinaryIO, Literal

import numpy as np
import numpy.typing as npt

type _Span = tuple[int, int]


def shown_times(
    source: str | PathLike[str], kind: Literal["video", "audio"]
) -> npt.NDArray[np.float64] | None:
    """None when an edit list or composition offsets make shown times differ from
    decode times."""
    with open(source, "rb") as file:
        found = _track(file, kind)
        if found is None:
            return None
        track, mdia, stbl = found
        if b"edts" in track or b"ctts" in stbl:
            return None
        return _decode_times(file, stbl[b"stts"]) / _timescale(file, mdia[b"mdhd"])


def composition_offsets(
    source: str | PathLike[str], kind: Literal["video", "audio"]
) -> npt.NDArray[np.int64]:
    """Each sample's pts minus its dts, in decode order and the track's time base."""
    with open(source, "rb") as file:
        found = _track(file, kind)
        assert found is not None
        stbl = found[2]
        if b"ctts" not in stbl:
            return np.zeros(_sample_count(file, stbl), np.int64)
        (count,) = struct.unpack(">I", _read(file, stbl[b"ctts"], 4, 4))
        runs = np.frombuffer(_read(file, stbl[b"ctts"], 8, 8 * count), ">u4")
        runs = runs.reshape(-1, 2)
        # Signed whatever the box version says, as FFmpeg reads it.
        offsets = runs[:, 1].view(">i4").astype(np.int64)
        return np.repeat(offsets, runs[:, 0])


def frame_count(
    source: str | PathLike[str], kind: Literal["video", "audio"]
) -> int | None:
    """How many frames the first video or audio track of a local MP4 holds, read
    from its sample table without decoding; None when it has no such track. A fragmented
    MP4 keeps its frames outside that table and counts 0. Raises ValueError when
    the file's tables can't be read."""
    with open(source, "rb") as file:
        try:
            found = _track(file, kind)
            if found is None:
                return None
            return _sample_count(file, found[2])
        except (KeyError, struct.error) as error:
            raise ValueError(f"{source}: unreadable MP4 tables") from error


type _Boxes = dict[bytes, _Span]


def _track(
    file: BinaryIO, kind: Literal["video", "audio"]
) -> tuple[_Boxes, _Boxes, _Boxes] | None:
    handler = b"vide" if kind == "video" else b"soun"
    moov = dict(_boxes(file, (0, file.seek(0, os.SEEK_END))))[b"moov"]
    for box, trak in _boxes(file, moov):
        if box != b"trak":
            continue
        track = dict(_boxes(file, trak))
        mdia = dict(_boxes(file, track[b"mdia"]))
        if _read(file, mdia[b"hdlr"], 8, 4) != handler:
            continue
        stbl = dict(_boxes(file, dict(_boxes(file, mdia[b"minf"]))[b"stbl"]))
        return track, mdia, stbl
    return None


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


def _sample_count(file: BinaryIO, stbl: _Boxes) -> int:
    (count,) = struct.unpack(">I", _read(file, stbl[b"stsz"], 8, 4))
    return int(count)


def _timescale(file: BinaryIO, mdhd: _Span) -> int:
    version = _read(file, mdhd, 0, 1)[0]
    (timescale,) = struct.unpack(">I", _read(file, mdhd, 20 if version else 12, 4))
    return int(timescale)


def _decode_times(file: BinaryIO, stts: _Span) -> npt.NDArray[np.float64]:
    (count,) = struct.unpack(">I", _read(file, stts, 4, 4))
    runs = np.frombuffer(_read(file, stts, 8, 8 * count), dtype=">u4").reshape(-1, 2)
    durations = np.repeat(runs[:, 1].astype(np.int64), runs[:, 0])
    return (np.cumsum(durations) - durations).astype(np.float64)

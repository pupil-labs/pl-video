import io
import os
import struct
import urllib.parse
import urllib.request
from http.client import HTTPResponse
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
    moov, track, mdia, stbl = found
    if b"edts" in track or b"ctts" in stbl:
        return None
    return _decode_times(moov, stbl[b"stts"]) / _timescale(moov, mdia[b"mdhd"])


def composition_offsets(
    source: str | PathLike[str], kind: Literal["video", "audio"]
) -> npt.NDArray[np.int64]:
    """Each sample's pts minus its dts, in decode order and the track's time base.

    `source` is a local file or an http(s) URL whose server takes range requests.
    """
    with _open(source) as file:
        found = _track(file, kind)
    assert found is not None
    moov, _, _, stbl = found
    if b"ctts" not in stbl:
        return np.zeros(_sample_count(moov, stbl), np.int64)
    (count,) = struct.unpack(">I", _read(moov, stbl[b"ctts"], 4, 4))
    runs = np.frombuffer(_read(moov, stbl[b"ctts"], 8, 8 * count), ">u4")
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
            return _sample_count(found[0], found[3])
        except (KeyError, struct.error) as error:
            raise ValueError(f"{source}: unreadable MP4 tables") from error


type _Boxes = dict[bytes, _Span]


def _open(source: str | PathLike[str]) -> BinaryIO:
    if os.path.isfile(source):
        return open(source, "rb")
    return io.BufferedReader(_Ranges(str(source)), buffer_size=64 * 1024)


class _Ranges(io.RawIOBase):
    def __init__(self, url: str) -> None:
        if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
            raise ValueError(f"{url}: not a local file or an http(s) URL")
        self._url = url
        self._position = 0
        # A presigned URL takes GET only, so a byte's range tells the size.
        with self._request("bytes=0-0") as response:
            if response.status != 206:
                raise ValueError(f"{url}: the server takes no range requests")
            self._size = int(response.headers["Content-Range"].rpartition("/")[2])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        start = {os.SEEK_SET: 0, os.SEEK_CUR: self._position, os.SEEK_END: self._size}
        self._position = start[whence] + offset
        return self._position

    def readinto(self, buffer: memoryview) -> int:  # type: ignore[override]
        last = min(self._position + len(buffer), self._size) - 1
        if last < self._position:
            return 0
        with self._request(f"bytes={self._position}-{last}") as r:
            data = r.read()
        buffer[: len(data)] = data
        self._position += len(data)
        return len(data)

    def _request(self, byte_range: str) -> HTTPResponse:
        # __init__ allows http(s) only.
        request = urllib.request.Request(  # noqa: S310
            self._url, headers={"Range": byte_range}
        )
        return urllib.request.urlopen(request)  # type: ignore[no-any-return]  # noqa: S310


def _track(
    file: BinaryIO, kind: Literal["video", "audio"]
) -> tuple[BinaryIO, _Boxes, _Boxes, _Boxes] | None:
    """The track's boxes, and the moov box in memory to read them from."""
    handler = b"vide" if kind == "video" else b"soun"
    start, end = dict(_boxes(file, (0, file.seek(0, os.SEEK_END))))[b"moov"]
    file.seek(start)
    moov = _Moov(file.read(end - start), start)
    for box, trak in _boxes(moov, (start, end)):
        if box != b"trak":
            continue
        track = dict(_boxes(moov, trak))
        mdia = dict(_boxes(moov, track[b"mdia"]))
        if _read(moov, mdia[b"hdlr"], 8, 4) != handler:
            continue
        stbl = dict(_boxes(moov, dict(_boxes(moov, mdia[b"minf"]))[b"stbl"]))
        return moov, track, mdia, stbl
    return None


class _Moov(io.BytesIO):
    def __init__(self, data: bytes, start: int) -> None:
        super().__init__(data)
        self._start = start

    def seek(self, position: int, whence: int = os.SEEK_SET) -> int:
        assert whence == os.SEEK_SET
        return super().seek(position - self._start) + self._start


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

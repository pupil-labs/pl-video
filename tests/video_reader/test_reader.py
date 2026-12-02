import re
import threading
from collections.abc import Iterable, Iterator
from fractions import Fraction
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, assert_type

import av
import numpy as np
import pytest

from pupil_labs.video_reader import (
    AudioReader,
    Selection,
    VideoFrame,
    VideoReader,
    frame_count,
)
from pupil_labs.video_reader import reader as reader_module
from pupil_labs.video_reader._decoder import Decoder
from pupil_labs.video_reader._mp4 import shown_times
from tests.conftest import TEST_DATA_PATH

DATA = TEST_DATA_PATH
VIDEO = DATA / "Neon Scene Camera - audio off.mp4"
LENGTH = 175
MP4S = sorted(str(p.relative_to(DATA)) for p in DATA.glob("**/*.mp4"))
UNUSUAL = [
    "duplicate_pts.mp4",
    "multi_duplicate_pts.mp4",
    "out_of_order_pts.mp4",
    "way_out_of_order_pts.mp4",
    "silently_skipped_corrupt_frame.mp4",
]


@pytest.fixture
def reader() -> VideoReader:
    return VideoReader(VIDEO)


KEYS: list[Any] = [
    slice(None),
    slice(10, 100, 7),
    slice(None, None, -1),
    slice(150, 20, -13),
    slice(-5, None),
    slice(200, 300),
    slice(None, None, 2**64 - 1),
    np.arange(LENGTH) % 3 == 0,
    [i % 2 == 0 for i in range(LENGTH)],
    [5, 3, 5, -1, 0],
    np.array([170, 2, 2, 90], dtype=np.int16),
    np.array([], dtype=np.int64),
]


@pytest.mark.parametrize("key", KEYS)
def test_a_key_selects_what_it_selects_from_arange(
    reader: VideoReader,
    key: Any,  # noqa: ANN401
) -> None:
    expected = np.arange(LENGTH)[key]

    selection = reader[key]

    assert len(selection) == len(expected)
    assert [frame.index for frame in selection] == expected.tolist()


@pytest.mark.parametrize(
    "key",
    [LENGTH, -LENGTH - 1, [0, LENGTH], np.array([True, False]), 1.5],
)
def test_a_key_fails_where_it_fails_on_arange(reader: VideoReader, key: Any) -> None:  # noqa: ANN401
    with pytest.raises(IndexError) as numpy_error:
        np.arange(LENGTH)[key]

    with pytest.raises(
        type(numpy_error.value), match=re.escape(str(numpy_error.value))
    ):
        reader[key]


@pytest.mark.parametrize(
    "key",
    [True, np.False_, np.array(3), np.array([[1, 2]]), None, (1, 2), ([1, 2],), ...],
)
def test_a_key_numpy_reads_differently_is_refused(
    reader: VideoReader,
    key: Any,  # noqa: ANN401
) -> None:
    with pytest.raises((TypeError, IndexError)):
        reader[key]


def test_an_integer_returns_the_frame_at_that_position(reader: VideoReader) -> None:
    assert reader[3].index == 3
    assert reader[np.int64(-1)].index == LENGTH - 1
    assert_type(reader[np.int64(3)], VideoFrame)
    assert_type(reader[np.arange(3)], Selection[VideoFrame])


def test_a_selection_of_a_selection_counts_from_the_selection(
    reader: VideoReader,
) -> None:
    assert reader[10:100][::2][3].index == 16
    assert [f.index for f in reader[::-1][[0, 2]]] == [LENGTH - 1, LENGTH - 3]


def test_a_selection_is_fixed_and_checked_when_made(reader: VideoReader) -> None:
    key = np.array([1, 2, 3])
    selection = reader[key]
    key[:] = 0

    assert [frame.index for frame in selection] == [1, 2, 3]
    with pytest.raises(IndexError):
        reader[[0, LENGTH]]


def test_a_selection_decodes_nothing_until_a_frame_is_asked_for() -> None:
    reader = VideoReader(VIDEO)
    reader.close()

    selection = reader[::2]

    assert len(selection) == (LENGTH + 1) // 2
    with pytest.raises(AssertionError, match="Container is not open"):
        selection[0]


def test_a_frame_stays_unchanged_after_the_reader_moves_on(reader: VideoReader) -> None:
    frames = [reader[70], *reader[[100, 30]]]
    images = [frame.bgr.copy() for frame in frames]

    for i in [71, 150, 0, 69, 70]:
        reader[i].bgr  # noqa: B018
    for frame in reader[::-3]:
        frame.bgr  # noqa: B018

    assert [frame.index for frame in frames] == [70, 100, 30]
    for frame, image in zip(frames, images, strict=True):
        assert np.array_equal(frame.bgr, image)


@pytest.mark.parametrize("name", UNUSUAL)
def test_random_access_returns_what_reading_in_order_returns(name: str) -> None:
    in_order = [(f.index, f.pts, f.gray.tobytes()) for f in VideoReader(DATA / name)]
    reader = VideoReader(DATA / name)
    order = np.random.default_rng(0).permutation(len(reader))

    for i in order[:300]:
        frame = reader[int(i)]
        assert (frame.index, frame.pts, frame.gray.tobytes()) == in_order[i]
    for i, frame in zip(order[:300], reader[order[:300]], strict=True):
        assert (frame.index, frame.pts, frame.gray.tobytes()) == in_order[i]
    for i in order[:5]:
        [frame] = reader[[i]]
        assert (frame.index, frame.pts, frame.gray.tobytes()) == in_order[i]


def test_a_dropped_frame_repeats_the_next_one_however_it_is_asked_for() -> None:
    reader = VideoReader(DATA / "silently_skipped_corrupt_frame.mp4")
    following = reader[221].gray

    [alone] = reader[[220]]

    assert (alone.index, alone.pts) == (220, 79596181)
    assert np.array_equal(alone.gray, following)
    assert np.array_equal(reader[220].gray, following)


@pytest.mark.parametrize("name", MP4S)
def test_timestamps_are_the_frames_times(name: str) -> None:
    reader = VideoReader(DATA / name)

    assert reader.timestamps.tolist() == [frame.time for frame in reader]


def test_a_fragmented_mp4_keeps_no_times_in_its_tables(tmp_path: Path) -> None:
    path = tmp_path / "fragmented.mp4"
    with av.open(path, "w", options={"movflags": "frag_keyframe+empty_moov"}) as out:
        stream = out.add_stream("libx264", rate=1)
        stream.width = stream.height = 64
        stream.time_base = Fraction(1, 1)
        frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), "bgr24")
        out.mux([*stream.encode(frame), *stream.encode()])

    times = shown_times(path, "video")

    assert times is not None
    assert len(times) == 0


def _encode(
    path: Path, codec: str, params: str, options: dict[str, str] | None = None
) -> Path:
    gradient = np.tile(np.arange(64, dtype=np.uint8) * 4, (64, 1))
    with av.open(path, "w", options=options) as out:
        stream = out.add_stream(codec, rate=30, options={f"{codec[3:]}-params": params})
        assert isinstance(stream, av.VideoStream)
        stream.width = stream.height = 64
        for i in range(40):
            image = np.stack([np.roll(gradient, i, axis=1), gradient.T, gradient], -1)
            out.mux(stream.encode(av.VideoFrame.from_ndarray(image, "bgr24")))
        out.mux(stream.encode())
    return path


@pytest.fixture
def b_frames(tmp_path: Path) -> Path:
    return _encode(tmp_path / "b-frames.mp4", "libx264", "bframes=3:keyint=12")


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("b.mp4", None),
        ("b.mkv", None),
        ("fragmented.mp4", {"movflags": "frag_keyframe+empty_moov"}),
    ],
)
@pytest.mark.parametrize(
    ("codec", "params"),
    [
        ("libx264", "bframes=3:keyint=12"),
        ("libx264", "bframes=3:keyint=12:open-gop=1"),
        ("libx265", "bframes=3:keyint=3:log-level=error"),
    ],
)
def test_b_frames_read_as_decoding_in_order(
    tmp_path: Path, codec: str, params: str, name: str, options: dict[str, str] | None
) -> None:
    path = _encode(tmp_path / name, codec, params, options)
    with av.open(path) as container:
        frames = sorted(container.decode(), key=lambda f: f.pts or 0)
        decoded = [(f.pts, f.to_ndarray(format="bgr24").tobytes()) for f in frames]
        times = [f.time for f in frames]
    reader = VideoReader(path)
    order = np.random.default_rng(0).permutation(len(reader))

    def read(frames: Iterable[VideoFrame]) -> list[tuple[int, bytes]]:
        return [(f.pts, f.bgr.tobytes()) for f in frames]

    assert reader.timestamps.tolist() == times
    assert reader.duration == pytest.approx(len(reader) / 30, abs=0.002)
    assert read(reader) == decoded
    assert read(reader[::-1]) == decoded[::-1]
    assert read(reader[order]) == [decoded[i] for i in order]
    assert read(reader[int(i)] for i in order) == [decoded[i] for i in order]


def test_an_mkv_lasts_until_its_last_frame_ends(tmp_path: Path) -> None:
    path = tmp_path / "long-last.mkv"
    with av.open(path, "w") as out:
        stream = out.add_stream(
            "libx264", rate=30, options={"x264-params": "bframes=0"}
        )
        stream.width = stream.height = 64
        image = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), "bgr24")
        packets = [p for _ in range(10) for p in stream.encode(image)]
        packets += stream.encode()
        packets[-1].duration = 30
        out.mux(packets)

    assert VideoReader(path).duration == pytest.approx(9 / 30 + 1)


def test_a_file_neither_mp4_nor_mkv_is_refused(tmp_path: Path) -> None:
    path = _encode(tmp_path / "b.ts", "libx264", "bframes=3")

    with pytest.raises(ValueError, match="mpegts is not MP4 or MKV"):
        VideoReader(path)


def test_b_frames_get_their_timestamps_from_the_tables(
    b_frames: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with av.open(b_frames) as container:
        pts = [p.pts for p in container.demux(video=0) if p.pts is not None]
    assert pts != sorted(pts)
    monkeypatch.setattr(reader_module, "_read_timestamps", None)

    reader = VideoReader(b_frames)

    assert [frame.pts for frame in reader] == sorted(pts)
    assert reader.timestamps.tolist() == [frame.time for frame in reader]


class _ServesRanges(SimpleHTTPRequestHandler):
    def do_HEAD(self) -> None:
        # As a presigned cloud storage URL, which is signed for GET only.
        self.send_error(403)

    def do_GET(self) -> None:
        if "Range" not in self.headers:
            super().do_GET()
            return
        data = Path(self.translate_path(self.path)).read_bytes()
        first, last = self.headers["Range"].removeprefix("bytes=").split("-")
        start, end = int(first), min(int(last or len(data)), len(data) - 1)
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self.wfile.write(data[start : end + 1])


@pytest.fixture
def served(tmp_path: Path, request: pytest.FixtureRequest) -> Iterator[str]:
    handler = partial(getattr(request, "param", _ServesRanges), directory=tmp_path)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}"
        server.shutdown()


def test_a_url_has_the_timestamps_of_its_file(
    served: str, b_frames: Path, tmp_path: Path
) -> None:
    neon = tmp_path / "neon.mp4"
    neon.write_bytes((DATA / "Neon Scene Camera - audio on.mp4").read_bytes())

    for file in [neon, b_frames]:
        url = f"{served}/{file.name}"
        local = VideoReader(file).timestamps.tolist()
        assert VideoReader(url).timestamps.tolist() == local
    audio = AudioReader(neon).timestamps.tolist()
    assert AudioReader(f"{served}/{neon.name}").timestamps.tolist() == audio


@pytest.mark.parametrize("served", [SimpleHTTPRequestHandler], indirect=True)
def test_a_url_without_range_requests_reads_frames(served: str, b_frames: Path) -> None:
    local = VideoReader(b_frames)

    remote = VideoReader(f"{served}/{b_frames.name}")

    assert remote[30].pts == local[30].pts
    assert remote.timestamps.tolist() == local.timestamps.tolist()


def test_a_decoder_seeks_again_for_a_frame_it_already_handed_out() -> None:
    decoder = Decoder(DATA / "out_of_order_pts.mp4")
    decoder.collect(2000, [2330])

    frames = decoder.collect(2000, [2329, 2330])

    assert sorted(frames) == [2329, 2330]


@pytest.mark.parametrize("name", MP4S)
def test_frame_count_reads_the_tables(name: str) -> None:
    path = DATA / name
    with av.open(path) as container:
        has_audio = bool(container.streams.audio)

    assert frame_count(path, "video") == len(VideoReader(path))
    if has_audio:
        assert frame_count(path, "audio") == len(AudioReader(path))
    else:
        assert frame_count(path, "audio") is None


def test_frame_count_of_a_cut_short_mp4_raises(tmp_path: Path) -> None:
    path = tmp_path / "cut.mp4"
    path.write_bytes(VIDEO.read_bytes()[:24])

    with pytest.raises(ValueError, match="unreadable MP4 tables"):
        frame_count(path, "video")

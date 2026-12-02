from collections import deque
from collections.abc import Iterator
from functools import cached_property
from itertools import chain, dropwhile
from os import PathLike

import av
import av.error
import numpy as np
import numpy.typing as npt
from av.video.stream import VideoStream

from pupil_labs.video_reader._mp4 import composition_offsets
from pupil_labs.video_reader.frame import VideoFrame

ALL_THREADS = 0
# Frames below a megapixel decode too fast to keep more threads busy.
FEW_THREADS = 4


class Decoder:
    def __init__(
        self,
        path: str | PathLike[str],
        threads: int | None = None,
    ) -> None:
        self._source = path
        self._container = av.open(path, "r")
        self.stream = self._container.streams.video[0]
        self._codec = self.stream.codec_context
        self._b_frames = self._codec.has_b_frames > 0
        self.big_frames = self._codec.width * self._codec.height >= 1_000_000
        if threads is None:
            threads = ALL_THREADS if self.big_frames else FEW_THREADS
        self.stream.thread_type = "FRAME"
        self._codec.thread_count = threads
        self._entries = self.stream.index_entries
        tb = self.stream.time_base
        assert tb is not None
        self._tb_num, self._tb_den = tb.numerator, tb.denominator
        self._packets: Iterator[av.Packet[VideoStream]] = self._container.demux(
            self.stream
        )
        self._upcoming: list[av.Packet[VideoStream]] = []
        self._next_start = 0
        self._at_end = False
        self._queue: deque[av.Packet[VideoStream]] = deque()
        self._slots: dict[int, deque[int]] = {}
        self._groups: deque[_Group] = deque()
        self._drain_at_group_end = True
        self._ahead: dict[int, VideoFrame] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def close(self) -> None:
        self._container.close()

    @property
    def width(self) -> int:
        return self._codec.width

    @property
    def height(self) -> int:
        return self._codec.height

    @property
    def average_rate(self) -> float:
        rate = self.stream.average_rate
        assert rate is not None
        return float(rate)

    @property
    def duration(self) -> float:
        assert self.stream.duration is not None
        return float(self.stream.duration * self._tb_num / self._tb_den)

    def group_of(self, index: int) -> tuple[int, int]:
        keyframe = self.keyframe_before(index)
        start = keyframe + self._leading(keyframe)
        if index < start:
            keyframe = self.keyframe_before(keyframe - 1)
            start = keyframe + self._leading(keyframe)
        following = self._entries.search_timestamp(
            self._entries[keyframe].timestamp + 1, backward=False
        )
        if following < 0:
            return start, len(self._entries)
        return start, following + self._leading(following)

    def keyframe_before(self, index: int) -> int:
        return self._entries.search_timestamp(
            self._entries[index].timestamp, backward=True
        )

    def produces(self, index: int) -> bool:
        """Whether decoding on reaches `index` without decoding frames it skips."""
        for group in self._groups:
            if group.start <= index < group.stop:
                return not group.produced(index)
        return (
            bool(self._groups)
            and not self._queue
            and not self._at_end
            and index >= self._next_start
            and self.keyframe_before(index) == self.keyframe_before(self._next_start)
        )

    def sibling(self, threads: int) -> "Decoder":
        decoder = Decoder(self._source, threads)
        decoder._offsets = self._offsets
        return decoder

    @cached_property
    def _offsets(self) -> npt.NDArray[np.int64] | None:
        if not self._b_frames:
            return None
        try:
            offsets = composition_offsets(self._source, "video")
        except ValueError:
            return None
        return offsets if len(offsets) == len(self._entries) else None

    def _leading(self, keyframe: int) -> int:
        offsets = self._offsets if keyframe else None
        if offsets is None:
            return 0
        entries = self._entries
        shown = entries[keyframe].timestamp + offsets[keyframe]
        after = keyframe + 1
        while after < len(offsets) and (
            entries[after].timestamp + offsets[after] < shown
        ):
            after += 1
        return after - keyframe - 1

    def collect(self, start: int, targets: list[int]) -> dict[int, VideoFrame]:
        wanted = set(targets)
        if not all(i in self._ahead or self.produces(i) for i in wanted):
            self.seek(start)
        last = max(targets)
        unneeded = self._unneeded_after(last)
        found = {i: self._ahead[i] for i in wanted if i in self._ahead}
        ahead: dict[int, VideoFrame] = {}
        while len(found) < len(wanted):
            if unneeded is not None and len(self._queue) <= unneeded:
                frames = self._stop()
                if not wanted <= {f.index for f in frames} | found.keys():
                    self.seek(start)
                    unneeded = None
            else:
                frames = self.step()
            for frame in frames:
                if frame.index in wanted:
                    found[frame.index] = frame
                elif frame.index > last:
                    ahead[frame.index] = frame
        self._ahead = ahead
        return found

    def _unneeded_after(self, last: int) -> int | None:
        for group in self._groups:
            if group.start <= last < group.stop - 1:
                cutoff = group.pts[last - group.start]
                if any(p.pts is not None and p.pts <= cutoff for p in self._upcoming):
                    return None
                needed = [
                    i
                    for i, p in enumerate(self._queue)
                    if p.pts is not None and p.pts <= cutoff
                ]
                return len(self._queue) - needed[-1] - 1 if needed else len(self._queue)
        return None

    def _stop(self) -> list[VideoFrame]:
        """Decode what was fed and drop the rest; the next frame needs a seek."""
        frames = self._place(self._decode(None))
        self._codec.flush_buffers()
        self._queue.clear()
        self._slots.clear()
        self._groups.clear()
        self._at_end = True
        return frames

    def seek(self, start: int) -> None:
        keyframe = self.keyframe_before(start)
        dts = self._entries[keyframe].timestamp
        # MP4 seeks by presentation time, which a keyframe has at or after its dts,
        # so it lands on an earlier keyframe when frames show long after they decode.
        self._container.seek(dts, stream=self.stream, backward=False)
        self._packets = dropwhile(
            lambda packet: packet.dts is None or packet.dts < dts,
            self._container.demux(self.stream),
        )
        self._upcoming = []
        self._next_start = start
        self._at_end = False
        self._queue.clear()
        self._slots.clear()
        self._groups.clear()
        self._drain_at_group_end = True
        self._ahead = {}
        self._load_group(after_seek=True, own_leading=start == keyframe)

    def step(self) -> list[VideoFrame]:
        if not self._queue:
            # Frames shown before the next keyframe need it decoded first.
            leads = self._leading_packets(self._upcoming) > 0
            if (
                self._groups
                and not self._at_end
                and (not self._drain_at_group_end or leads)
            ):
                self._load_group()
                return []
            return self._drain()
        return self._place(self._decode(self._queue.popleft()))

    def _decode(self, packet: "av.Packet[VideoStream] | None") -> list[av.VideoFrame]:
        try:
            return self._codec.decode(packet)
        except av.error.InvalidDataError:
            return []

    def _drain(self) -> list[VideoFrame]:
        frames = self._place(self._decode(None))
        while self._groups:
            frames += self._complete_group()
        self._codec.flush_buffers()
        if not self._at_end:
            self._load_group()
            self._drain_at_group_end = False
        return frames

    def _place(self, decoded: list[av.VideoFrame]) -> list[VideoFrame]:
        frames: list[VideoFrame] = []
        for image in decoded:
            pts = image.pts
            assert pts is not None
            slots = self._slots.get(pts)
            if not slots:
                continue
            index = slots.popleft()
            if not slots:
                del self._slots[pts]
            frame = self._frame(index, pts, image)
            frames.append(frame)
            while self._groups and index >= self._groups[0].stop:
                frames += self._complete_group()
            if self._groups and self._groups[0].start <= index:
                group = self._groups[0]
                group.add(index, image)
                if group.complete:
                    self._groups.popleft()
        return frames

    def _complete_group(self) -> list[VideoFrame]:
        group = self._groups.popleft()
        filled = []
        for index, pts in group.missing():
            self._slots[pts].remove(index)
            if not self._slots[pts]:
                del self._slots[pts]
            source = group.fill_for(index)
            if source is None:
                raise RuntimeError(f"frame {index}: no frame of its group decodes")
            filled.append(self._frame(index, pts, source))
        return filled

    def _frame(self, index: int, pts: int, image: av.VideoFrame) -> VideoFrame:
        time = float(pts) * self._tb_num / self._tb_den
        return VideoFrame(index, time, pts, image)

    def _load_group(self, after_seek: bool = False, own_leading: bool = False) -> None:
        packets = self._read_group_and_peek()
        leading = self._leading_packets(packets)
        kept = packets[:1] + packets[1 + leading :]
        shown = packets if own_leading else kept
        if after_seek:
            # The keyframe's leading frames need the group before to decode.
            packets = kept
        shown = shown + self._upcoming[1 : 1 + self._leading_packets(self._upcoming)]
        group = _Group(
            self._next_start, sorted(p.pts for p in shown if p.pts is not None)
        )
        for index, pts in enumerate(group.pts, group.start):
            self._slots.setdefault(pts, deque()).append(index)
        self._next_start = group.stop
        self._groups.append(group)
        self._queue.extend(packets)

    def _read_group_and_peek(self) -> list["av.Packet[VideoStream]"]:
        read = chain(self._upcoming, self._packets)
        self._upcoming = []
        packets: list[av.Packet[VideoStream]] = []
        for packet in read:
            if packet.pts is None:
                continue
            if packet.is_keyframe and packets:
                self._upcoming.append(packet)
                break
            packets.append(packet)
        else:
            self._at_end = True
        if self._offsets is not None and self._upcoming:
            shown = self._upcoming[0].pts
            assert shown is not None
            for packet in read:
                if packet.pts is None:
                    continue
                self._upcoming.append(packet)
                if packet.is_keyframe or packet.pts >= shown:
                    break
        return packets

    def _leading_packets(self, packets: list["av.Packet[VideoStream]"]) -> int:
        if self._offsets is None or not packets:
            return 0
        shown = packets[0].pts
        assert shown is not None
        count = 0
        for packet in packets[1:]:
            if packet.pts is None or packet.pts >= shown:
                break
            count += 1
        return count


class _Group:
    def __init__(self, start: int, pts: list[int]) -> None:
        self.start = start
        self.stop = start + len(pts)
        self.pts = pts
        self._produced: set[int] = set()
        self._lowest_missing = start
        self._held: dict[int, av.VideoFrame] = {}
        self._latest: tuple[int, av.VideoFrame] | None = None

    def produced(self, index: int) -> bool:
        return index in self._produced

    @property
    def complete(self) -> bool:
        return len(self._produced) == len(self.pts)

    def add(self, index: int, image: av.VideoFrame) -> None:
        self._produced.add(index)
        if index > self._lowest_missing:
            self._held[index] = image
        while self._lowest_missing in self._produced:
            self._lowest_missing += 1
        if self._latest is None or index > self._latest[0]:
            self._latest = index, image

    def missing(self) -> list[tuple[int, int]]:
        return [
            (index, pts)
            for index, pts in enumerate(self.pts, self.start)
            if index not in self._produced
        ]

    def fill_for(self, index: int) -> av.VideoFrame | None:
        following = [i for i in self._held if i > index]
        if following:
            return self._held[min(following)]
        return None if self._latest is None else self._latest[1]

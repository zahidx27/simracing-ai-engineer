"""Real-time corner coaching: post-corner feedback and brake-zone prediction."""

from __future__ import annotations

from src.knowledge.models import Corner, TrackInfo
from src.processing.lap_trace import LapTrace
from src.processing.message_queue import MessagePriority, PriorityMessage

_FEEDBACK_LIFETIME_S = 4.0
_WARNING_LIFETIME_S = 0.5
_ENTRY_SPEED_MARGIN_KMH = 3.0

class CornerCoach:
    """Emit per-corner feedback from the live telemetry stream."""

    def __init__(self, track: TrackInfo, *, delta_threshold: float = 0.05) -> None:
        self._track = track
        self._threshold = delta_threshold
        self._last_corner: Corner | None = None
        self._corner_entry_timestamp: float | None = None
        self._reference: LapTrace | None = None
        self._entry_speed_excess_kmh = 0.0

    def set_reference(self, trace: LapTrace) -> None:
        """Update the reference (personal best) trace."""
        self._reference = trace
        self._last_corner = None
        self._corner_entry_timestamp = None

    def process(
        self,
        position: float,
        speed_kmh: float,
        elapsed_s: float,
        timestamp: float,
    ) -> list[PriorityMessage]:
        """Feed one telemetry sample and return generated coaching messages.

        ``timestamp`` is the monotonic capture time. It is used for measuring
        corner duration because the simulator lap clock resets at the line.
        ``elapsed_s`` remains in the interface for compatibility.
        """
        del elapsed_s

        messages: list[PriorityMessage] = []
        current_corner = self._track.corner_at(position)
        corner_changed = current_corner != self._last_corner

        # We have exited the previous corner, or transitioned directly to
        # another corner. Finalise the previous corner before entering the next.
        if corner_changed and self._last_corner is not None:
            if self._reference is not None and self._corner_entry_timestamp is not None:
                messages.extend(
                    self._post_corner(
                        self._last_corner,
                        self._corner_entry_timestamp,
                        timestamp,
                    )
                )
            self._corner_entry_timestamp = None

        # Record the entry time and speed when crossing into a corner.
        if corner_changed and current_corner is not None:
            self._corner_entry_timestamp = timestamp
            if self._reference is not None:
                self._entry_speed_excess_kmh = speed_kmh - self._reference.speed_at(position)

        self._last_corner = current_corner
        return messages

    def _reference_corner_time(self, corner: Corner) -> float:
        """Return reference duration, including start/finish-line wrapping."""
        assert self._reference is not None

        if corner.entry <= corner.exit:
            return self._reference.segment_time(corner.entry, corner.exit)

        # The corner crosses position 1.0 -> 0.0.
        before_line = (
            self._reference.time_at(1.0)
            - self._reference.time_at(corner.entry)
        )
        after_line = (
            self._reference.time_at(corner.exit)
            - self._reference.time_at(0.0)
        )
        return before_line + after_line

    def _post_corner(
        self,
        corner: Corner,
        entry_timestamp: float,
        exit_timestamp: float,
    ) -> list[PriorityMessage]:
        assert self._reference is not None

        actual_time = exit_timestamp - entry_timestamp
        if actual_time < 0:
            return []

        ref_time = self._reference_corner_time(corner)
        delta = actual_time - ref_time

        if abs(delta) < self._threshold:
            return []

        direction = "lost" if delta > 0 else "gained"
        text = f"[{corner.name}] {direction} {abs(delta):.2f}s vs best"
        if delta > 0 and self._entry_speed_excess_kmh >= _ENTRY_SPEED_MARGIN_KMH:
            text += f", entered {self._entry_speed_excess_kmh:.0f} km/h faster. Try braking earlier"
        return [
            PriorityMessage(
                priority=MessagePriority.NORMAL,
                timestamp=exit_timestamp,
                text=text,
                corner=corner.name,
                expires_at=exit_timestamp + _FEEDBACK_LIFETIME_S,
            )
        ]

    def _brake_check(
        self,
        position: float,
        speed_kmh: float,
        timestamp: float,
    ) -> PriorityMessage | None:
        assert self._reference is not None

        next_corner = self._next_corner(position)
        if next_corner is None:
            return None

        dist = next_corner.entry - position
        if dist < 0:
            dist += 1.0
        if dist > 0.05:
            return None

        ref_speed = self._reference.speed_at(position)
        diff = speed_kmh - ref_speed

        if abs(diff) < 3.0 or diff <= 0:
            return None

        return PriorityMessage(
            priority=MessagePriority.HIGH,
            timestamp=timestamp,
            text=(
                f"Approaching {next_corner.name}: "
                f"+{diff:.0f} km/h vs best — brake earlier"
            ),
            corner=next_corner.name,
            expires_at=(timestamp + _WARNING_LIFETIME_S),
        )

    def _next_corner(self, position: float) -> Corner | None:
        best = None
        best_dist = 2.0

        for corner in self._track.corners:
            dist = corner.entry - position
            if dist < 0:
                dist += 1.0
            if 0 < dist < best_dist:
                best = corner
                best_dist = dist

        return best

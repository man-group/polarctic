"""Group stored row slices into nonoverlapping read ranges for planned ArcticDB reads"""

from collections.abc import Iterator, Sequence


def plan_row_reads(
    slices: Sequence[tuple[int, int]],  # row ranges from ArcticDB's index layout (duplicates removed if same rows are stored across many columns)
    batch_hint: int,  # approximate source rows wanted in each backend read
    row_range: tuple[int | None, int | None] | None = None,  # allowed start/end positions
    n_rows: int | None = None,  # max rows to read from that start
) -> Iterator[tuple[int, int]]:
    """Yield nonoverlapping source-row ranges grouped by stored slices.

    Each range includes whole slices until its row count reaches or exceeds
    batch_hint. For example, a hint of 25 groups three 12-row slices into
    one 36-row read.

    Requested bounds can clip the first and last slices. Negative bounds
    follow Python slicing relative to the table's row count. n_rows limits
    source rows from the normalized start, before backend filtering.

    slices must contain the complete, ordered, contiguous table row layout,
    with duplicate column-group ranges already removed. Ends are exclusive.
    """
    if batch_hint <= 0:
        raise ValueError("batch_hint must be positive")

    if n_rows is not None and n_rows < 0:
        raise ValueError("n_rows must be nonnegative")

    # The last slice's exclusive end is the table's row count
    total_rows = slices[-1][1] if slices else 0

    # Convert negative and out-of-range bounds to absolute positions.
    # This follows ArcticDB's row-range behaviour
    lower, upper = row_range or (None, None)
    lower, upper, _ = slice(lower, upper).indices(total_rows)

    if n_rows is not None:
        # Apply the source-row limit after normalizing the start position
        upper = min(upper, lower + n_rows)

    # Build the range for the next backend read
    group_start: int | None = None
    group_end: int | None = None
    previous_end: int | None = None

    for start, end in slices:
        assert start >= 0 and end > start, "Invalid stored row slice"
        assert previous_end is None or start == previous_end, (
            "Stored row slices must be contiguous and ordered"
        )

        previous_end = end

        # Keep only the part inside the requested row range
        start = max(start, lower)
        end = min(end, upper)

        # Skip slices outside that range
        if start >= end:
            continue

        if group_start is None:
            group_start = start

        # Add this slice to the current read
        group_end = end

        # Emit the group once it reaches the hint
        if group_end - group_start >= batch_hint:
            yield group_start, group_end

            # Start a new read range
            group_start = None
            group_end = None

    # Return the remaining slices, even if below the hint
    if group_start is not None:
        assert group_end is not None
        yield group_start, group_end
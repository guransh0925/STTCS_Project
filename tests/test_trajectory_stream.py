import numpy as np

from core.trajectory_stream import PrevRowTracker


def test_tracker_calculates_consecutive_displacements():
    tracker = PrevRowTracker(np.array([4]))
    _, particle_indices, frames, gaps, dx, dy = tracker.update(
        np.array([4, 4, 4]), np.array([0, 1, 2]), np.array([1.0, 3.0, 6.0]), np.array([2.0, 1.0, 1.0])
    )

    np.testing.assert_array_equal(particle_indices, [0, 0])
    np.testing.assert_array_equal(frames, [1.0, 2.0])
    np.testing.assert_array_equal(gaps, [1.0, 1.0])
    np.testing.assert_array_equal(dx, [2.0, 3.0])
    np.testing.assert_array_equal(dy, [-1.0, 0.0])


def test_tracker_keeps_previous_row_across_batches():
    tracker = PrevRowTracker(np.array([1, 2]))
    tracker.update(np.array([1, 2]), np.array([0, 0]), np.array([0.0, 10.0]), np.array([0.0, 10.0]))

    _, indices, frames, gaps, dx, dy = tracker.update(
        np.array([2, 1]), np.array([1, 1]), np.array([12.0, 3.0]), np.array([8.0, 4.0])
    )

    np.testing.assert_array_equal(indices, [0, 1])
    np.testing.assert_array_equal(frames, [1.0, 1.0])
    np.testing.assert_array_equal(gaps, [1.0, 1.0])
    np.testing.assert_array_equal(dx, [3.0, 2.0])
    np.testing.assert_array_equal(dy, [4.0, -2.0])


def test_tracker_exposes_duplicate_gap_and_reverse_order():
    tracker = PrevRowTracker(np.array([1]))
    tracker.update(np.array([1]), np.array([5]), np.array([0.0]), np.array([0.0]))

    _, _, _, gaps, _, _ = tracker.update(
        np.array([1, 1, 1]), np.array([5, 7, 6]), np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0])
    )

    np.testing.assert_array_equal(gaps, [0.0, 2.0, -1.0])

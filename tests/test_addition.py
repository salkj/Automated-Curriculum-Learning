import numpy as np
import pytest

from acl.domains import addition as A

torch = pytest.importorskip("torch")


def test_batch_encodes_correct_sums():
    X, Y, a, b = A.make_batch(np.random.default_rng(0), 200, digits=3, max_digits=4, invert=True)
    assert X.shape == (200, 9) and Y.shape == (200, 5)
    for i in range(200):
        q = A.decode(X[i])[::-1].strip()
        x, y = q.split("+")
        assert int(x) == a[i] and int(y) == b[i] and a[i] < 1000
        assert int(A.decode(Y[i]).strip()) == a[i] + b[i]


def test_batch_is_seeded():
    x1 = A.make_batch(np.random.default_rng(5), 10, 2, 3)[0]
    x2 = A.make_batch(np.random.default_rng(5), 10, 2, 3)[0]
    np.testing.assert_array_equal(x1, x2)


def test_student_learns_one_digit_addition():
    st = A.AdditionStudent(
        np.random.default_rng(0), max_digits=2, hidden=64, batch_size=256, batches_per_step=20, lr=5e-3, device="cpu"
    )
    before, _ = st.evaluate(0, 500, np.random.default_rng(1))
    for _ in range(15):
        assert st.train(0) == 256 * 20
    after, cost = st.evaluate(0, 500, np.random.default_rng(1))
    assert cost == 500
    assert after > before + 0.3

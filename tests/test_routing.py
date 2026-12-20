import random

from src.routing import choose_variant, user_bucket


def test_hash_split_is_exact_and_sticky():
    for pct in (0, 30, 50, 70, 100):
        share = sum(choose_variant(u, pct, "hash") == "B" for u in range(1000)) / 1000
        assert abs(share - pct / 100) < 0.01
    assert choose_variant(123, 50, "hash") == choose_variant(123, 50, "hash")


def test_user_id_mod_2_like_task_example():
    # user_id % 100 < 50  <=> «50/50»
    assert choose_variant(7, 50, "hash") == "B" and choose_variant(49, 50, "hash") == "B"
    assert choose_variant(50, 50, "hash") == "A" and choose_variant(99, 50, "hash") == "A"
    assert user_bucket(205) == 5


def test_random_split_approximate():
    rng = random.Random(0)
    share = sum(choose_variant(None, 30, "random", rng) == "B" for _ in range(20000)) / 20000
    assert abs(share - 0.3) < 0.02


def test_no_staging_means_all_A():
    assert all(choose_variant(u, 80, "hash", b_available=False) == "A" for u in range(100))


def test_string_user_ids():
    assert 0 <= user_bucket("alice@example.com") < 100

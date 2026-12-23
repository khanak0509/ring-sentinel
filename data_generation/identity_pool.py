import numpy as np
from typing import List, Dict, Set


IDENTITY_SIGNALS = ["device_fingerprint", "ip_subnet", "bank_account_last4", "phone_prefix"]


def draw_legit_activity(rng: np.random.Generator, upper: int, light_user_fraction: float) -> int:
    if rng.random() < light_user_fraction:
        return int(rng.integers(0, 3))
    return int(rng.integers(0, upper))


class IdentityPool:

    def __init__(self, rng: np.random.Generator, pool_sizes: Dict[str, int] = None):
        if pool_sizes is None:
            pool_sizes = {
                "device_fingerprint": 200_000,
                "ip_subnet": 100_000,
                "bank_account_last4": 100_000,
                "phone_prefix": 100_000,
            }
        self.rng = rng
        self.pools: Dict[str, List[str]] = {}
        for signal, size in pool_sizes.items():
            self.pools[signal] = [f"{signal}_{i:06d}" for i in range(size)]
        self._used: Dict[str, Set[str]] = {sig: set() for sig in pool_sizes}

    def draw(self, signal_type: str) -> str:
        pool = self.pools[signal_type]
        return pool[self.rng.integers(0, len(pool))]

    def draw_unique(self, signal_type: str) -> str:
        pool = self.pools[signal_type]
        while True:
            val = pool[self.rng.integers(0, len(pool))]
            if val not in self._used[signal_type]:
                self._used[signal_type].add(val)
                return val

    def draw_shared(self, signal_type: str) -> str:
        val = self.draw(signal_type)
        self._used[signal_type].add(val)
        return val

    def draw_n_unique(self, signal_type: str, n: int) -> List[str]:
        pool = self.pools[signal_type]
        indices = self.rng.choice(len(pool), size=min(n, len(pool)), replace=False)
        return [pool[i] for i in indices]

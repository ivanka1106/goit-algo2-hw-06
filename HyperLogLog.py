from __future__ import annotations

import hashlib
import math
import re
import time
from dataclasses import dataclass
from typing import Iterable, Iterator, Tuple


# =============================================================================
# 1) LOADING / PARSING (IPv4 + IPv6, ignores invalid lines)
# =============================================================================

# Finds the first IPv4 or (simplified) IPv6 occurrence anywhere in the line
IP_ANY_REGEX = re.compile(
    r"(?P<ip>("
    r"(?:\d{1,3}\.){3}\d{1,3}"  # IPv4
    r"|"
    r"(?:[A-Fa-f0-9]{0,4}:){2,7}[A-Fa-f0-9]{0,4}"  # IPv6 (simplified)
    r"))"
)


def _is_valid_ipv4(ip: str) -> bool:
    parts = ip.split(".")
    if len(parts) != 4:
        return False
    for p in parts:
        if not p.isdigit():
            return False
        v = int(p)
        if v < 0 or v > 255:
            return False
    return True


def load_ips_from_log(path: str) -> Iterator[str]:
    """
    Streams IPs from a log file.
    - Ignores invalid lines (no IP match or invalid IPv4 octets)
    - Suitable for large files (generator, line-by-line)
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = IP_ANY_REGEX.search(line)  # search anywhere in line (not only at start)
            if not m:
                continue

            ip = m.group("ip")

            # Strict validation for IPv4; IPv6 accepted as matched by regex
            if "." in ip and not _is_valid_ipv4(ip):
                continue

            yield ip


# =============================================================================
# 2) EXACT COUNT (set) - from file, big-data friendly
# =============================================================================

def exact_unique_count_from_file(path: str) -> int:
    """
    Exact unique count using set.
    NOTE: set may consume a lot of memory for huge datasets (expected by the task).
    """
    s = set()
    for ip in load_ips_from_log(path):
        s.add(ip)
    return len(s)


# =============================================================================
# 3) HyperLogLog (approximate) implementation
# =============================================================================

@dataclass
class HyperLogLog:
    """
    Simple HyperLogLog (HLL).

    p: precision (typical 4..16). Number of registers m = 2^p.
    Std error approx = 1.04 / sqrt(m).
    """
    p: int = 12

    def __post_init__(self) -> None:
        if not (4 <= self.p <= 16):
            raise ValueError("p must be in [4, 16]")
        self.m = 1 << self.p
        self.registers = [0] * self.m

        # Bias correction constant alpha_m
        if self.m == 16:
            self.alpha = 0.673
        elif self.m == 32:
            self.alpha = 0.697
        elif self.m == 64:
            self.alpha = 0.709
        else:
            self.alpha = 0.7213 / (1.0 + 1.079 / self.m)

    @staticmethod
    def _hash64(value: str) -> int:
        # Stable 64-bit hash (blake2b, digest_size=8)
        h = hashlib.blake2b(value.encode("utf-8", errors="ignore"), digest_size=8)
        return int.from_bytes(h.digest(), "big", signed=False)

    @staticmethod
    def _rho(w: int, max_bits: int) -> int:
        """
        Rank = position of the first 1-bit in w (from MSB), i.e. leading zeros + 1.
        If w == 0 -> max_bits + 1.
        """
        if w == 0:
            return max_bits + 1
        return (max_bits - w.bit_length()) + 1

    def add(self, value: str) -> None:
        x = self._hash64(value)

        # First p bits select register
        idx = x >> (64 - self.p)

        # Remaining bits determine rank
        w = x & ((1 << (64 - self.p)) - 1)
        rank = self._rho(w, 64 - self.p)

        if rank > self.registers[idx]:
            self.registers[idx] = rank

    def count(self) -> int:
        inv_sum = 0.0
        zeros = 0
        for r in self.registers:
            inv_sum += 2.0 ** (-r)
            if r == 0:
                zeros += 1

        # Raw estimate
        E = self.alpha * (self.m ** 2) / inv_sum

        # Small-range correction (Linear Counting)
        if E <= 2.5 * self.m and zeros > 0:
            E = self.m * math.log(self.m / zeros)

        return int(round(E))


def hll_unique_count_from_file(path: str, p: int = 12) -> int:
    """
    Approximate unique count using HyperLogLog.
    Very memory efficient for large datasets.
    """
    hll = HyperLogLog(p=p)
    for ip in load_ips_from_log(path):
        hll.add(ip)
    return hll.count()


# =============================================================================
# 4) Benchmark + table output
# =============================================================================

def benchmark_file(path: str, hll_p: int = 12) -> Tuple[int, float, int, float]:
    # Exact (set)
    t0 = time.perf_counter()
    exact = exact_unique_count_from_file(path)
    t1 = time.perf_counter()

    # HLL
    t2 = time.perf_counter()
    approx = hll_unique_count_from_file(path, p=hll_p)
    t3 = time.perf_counter()

    return exact, (t1 - t0), approx, (t3 - t2)


def print_results_table(exact: int, exact_time: float, approx: int, approx_time: float) -> None:
    print("Результати порівняння:")
    print(f"{'':<25}{'Точний підрахунок':>18}{'HyperLogLog':>14}")
    print(f"{'Унікальні елементи':<25}{float(exact):>18.1f}{float(approx):>14.1f}")
    print(f"{'Час виконання (сек.)':<25}{exact_time:>18.2f}{approx_time:>14.2f}")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    log_path = "lms-stage-access.log"  # Place the file next to this script or set an absolute path

    # Quick sanity check (helps when you get zeros)
    # Uncomment if needed:
    # ips_preview = []
    # for i, ip in enumerate(load_ips_from_log(log_path)):
    #     ips_preview.append(ip)
    #     if i == 2:
    #         break
    # print("Preview IPs:", ips_preview)

    exact, exact_time, approx, approx_time = benchmark_file(log_path, hll_p=12)
    print_results_table(exact, exact_time, approx, approx_time)


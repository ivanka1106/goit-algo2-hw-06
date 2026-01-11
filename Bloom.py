from __future__ import annotations

import hashlib
from typing import Any, Dict, Iterable


class BloomFilter:
    """
    Bloom Filter for membership checks with minimal memory usage.

    - size: number of bits in the filter
    - num_hashes: number of hash functions (k)
    """

    def __init__(self, size: int, num_hashes: int) -> None:
        if not isinstance(size, int) or size <= 0:
            raise ValueError("size must be a positive integer")
        if not isinstance(num_hashes, int) or num_hashes <= 0:
            raise ValueError("num_hashes must be a positive integer")

        self.size = size
        self.num_hashes = num_hashes

        # One bit per position -> total bits = size (packed into bytes)
        self._bits = bytearray((size + 7) // 8)

    def _set_bit(self, index: int) -> None:
        self._bits[index // 8] |= (1 << (index % 8))

    def _get_bit(self, index: int) -> int:
        return (self._bits[index // 8] >> (index % 8)) & 1

    def _hash_indices(self, value: str) -> Iterable[int]:
        """
        Generate k indices using double hashing:
        h_i(x) = (h1(x) + i * h2(x)) mod m
        """
        data = value.encode("utf-8", errors="ignore")

        h1 = int.from_bytes(hashlib.sha256(data).digest(), "big")
        h2 = int.from_bytes(hashlib.md5(data).digest(), "big") or 1  # ensure non-zero

        for i in range(self.num_hashes):
            yield (h1 + i * h2) % self.size

    def add(self, value: str) -> None:
        if not isinstance(value, str):
            raise TypeError("BloomFilter accepts only strings")
        for idx in self._hash_indices(value):
            self._set_bit(idx)

    def contains(self, value: str) -> bool:
        if not isinstance(value, str):
            raise TypeError("BloomFilter accepts only strings")
        return all(self._get_bit(idx) == 1 for idx in self._hash_indices(value))


def check_password_uniqueness(
    bloom: BloomFilter,
    new_passwords: Iterable[Any],
) -> Dict[str, str]:
    """
    Check new passwords against an existing Bloom filter.

    Rules:
    - passwords are treated as strings (no user-side hashing required)
    - empty/whitespace strings and None are considered invalid
    - returns: {password: "вже використаний" | "унікальний" | "некоректний"}
    """
    results: Dict[str, str] = {}

    for p in new_passwords:
        # Validate and normalize to string
        if p is None:
            results["None"] = "некоректний"
            continue

        pwd = p if isinstance(p, str) else str(p)

        if pwd.strip() == "":
            results[pwd] = "некоректний"
            continue

        # Membership check
        if bloom.contains(pwd):
            results[pwd] = "вже використаний"
        else:
            results[pwd] = "унікальний"

    return results


if __name__ == "__main__":
    # Ініціалізація фільтра Блума
    bloom = BloomFilter(size=1000, num_hashes=3)

    # Додавання існуючих паролів
    existing_passwords = ["password123", "admin123", "qwerty123"]
    for password in existing_passwords:
        bloom.add(password)

    # Перевірка нових паролів
    new_passwords_to_check = ["password123", "newpassword", "admin123", "guest"]
    results = check_password_uniqueness(bloom, new_passwords_to_check)

    # Виведення результатів (як у прикладі з ДЗ)
    for password, status in results.items():
        print(f"Пароль '{password}' - {status}.")


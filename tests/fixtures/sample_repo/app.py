"""Sample module docstring."""

import os
from typing import List

CONSTANT = 42


def top_level(a, b):
    """Add two numbers."""
    return a + b


@staticmethod
def decorated_fn(x):
    return helper(x) + 1


def helper(x):
    return x * 2


class Service:
    """A sample service."""

    version = "1.0"

    def __init__(self, name):
        self.name = name

    def run(self, payload):
        result = top_level(payload, 1)
        return self.format(result)

    def format(self, value):
        return f"{self.name}: {value}"


if __name__ == "__main__":
    Service("demo").run(10)

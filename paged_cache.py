"""A small, dependency-free model of a paged KV cache.

The strings here stand in for tokens; no model or KV tensors are involved.
The example shows how a fixed pool of blocks can be shared and reclaimed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil
from typing import Hashable, Sequence


@dataclass
class Block:
    tokens: list[str] = field(default_factory=list)
    references: int = 1


@dataclass
class Request:
    context: Hashable
    blocks: list[int] = field(default_factory=list)


class PagedCache:
    """Allocate fixed-size blocks as requests grow.

    ``context`` stands for everything besides the token IDs that must match
    before reuse is safe: model and adapter, tokenization, positional settings,
    and any isolation boundary. This model trusts the caller to supply it.
    Only complete blocks at the beginning of a sequence are shared. A partial
    last block remains private, so appending never changes another request.
    """

    def __init__(self, block_size: int, block_count: int) -> None:
        if block_size <= 0 or block_count <= 0:
            raise ValueError("block_size and block_count must be positive")
        self.block_size = block_size
        self.block_count = block_count
        self.blocks: dict[int, Block] = {}
        self.requests: dict[str, Request] = {}

    @property
    def free_blocks(self) -> int:
        return self.block_count - len(self.blocks)

    def tokens_for(self, name: str) -> list[str]:
        return [token for block_id in self.requests[name].blocks
                for token in self.blocks[block_id].tokens]

    def _allocate(self) -> int:
        for block_id in range(self.block_count):
            if block_id not in self.blocks:
                self.blocks[block_id] = Block()
                return block_id
        raise MemoryError("The block pool is full")

    def start(self, name: str, tokens: Sequence[str], *, context: Hashable) -> int:
        """Start a request and return the number of token positions reused.

        An exact matching prefix can share complete blocks from a live request
        with the same context. Matching text in the middle is not sufficient:
        the preceding tokens also determine a position's cached state.
        """
        if name in self.requests:
            raise ValueError(f"Request {name!r} already exists")
        prefix = list(tokens)
        shared: list[int] = []
        for request in self.requests.values():
            if request.context != context:
                continue
            candidate: list[int] = []
            for block_id in request.blocks:
                block = self.blocks[block_id]
                start = len(candidate) * self.block_size
                if len(block.tokens) != self.block_size:
                    break
                if prefix[start:start + self.block_size] != block.tokens:
                    break
                candidate.append(block_id)
            if len(candidate) > len(shared):
                shared = candidate

        reused = len(shared) * self.block_size
        needed = ceil((len(prefix) - reused) / self.block_size)
        if needed > self.free_blocks:
            raise MemoryError("Not enough free blocks for this request")
        request = Request(context=context, blocks=shared.copy())
        self.requests[name] = request
        for block_id in shared:
            self.blocks[block_id].references += 1
        self.append(name, prefix[reused:])
        return reused

    def append(self, name: str, tokens: Sequence[str]) -> None:
        """Add tokens, allocating another block only when needed."""
        request = self.requests[name]
        pending = list(tokens)
        last = self.blocks[request.blocks[-1]] if request.blocks else None
        remaining = self.block_size - len(last.tokens) if last else 0
        needed = ceil(max(0, len(pending) - remaining) / self.block_size)
        if needed > self.free_blocks:
            raise MemoryError("Not enough free blocks to grow this request")
        for token in pending:
            if not request.blocks or len(self.blocks[request.blocks[-1]].tokens) == self.block_size:
                request.blocks.append(self._allocate())
            self.blocks[request.blocks[-1]].tokens.append(token)

    def release(self, name: str) -> None:
        """Release a request; blocks still used by others stay allocated."""
        request = self.requests.pop(name)
        for block_id in request.blocks:
            block = self.blocks[block_id]
            block.references -= 1
            if block.references == 0:
                del self.blocks[block_id]

    def describe(self) -> str:
        lines = [f"Pool: {len(self.blocks)}/{self.block_count} blocks in use"]
        for name, request in self.requests.items():
            blocks = " ".join(
                f"#{block_id}={self.blocks[block_id].tokens}"
                f" (refs {self.blocks[block_id].references})"
                for block_id in request.blocks
            )
            lines.append(f"  {name}: {blocks or '(empty)'}")
        return "\n".join(lines)


def main() -> None:
    print("Paged cache simulation: tokens represent positions, not actual KV tensors.\n")
    cache = PagedCache(block_size=2, block_count=5)
    context = ("same model", "same adapter", "same positions", "same isolation boundary")

    cache.start("A", ["System", "prompt", "ask"], context=context)
    print("Request A starts with three tokens:")
    print(cache.describe())

    reused = cache.start("B", ["System", "prompt", "check"], context=context)
    print(f"\nRequest B matches the first complete block: {reused} positions reused.")
    print(cache.describe())

    cache.append("A", ["next", "token"])
    print("\nRequest A grows and receives another block:")
    print(cache.describe())

    cache.release("A")
    print("\nRelease A. B still holds the shared prefix block:")
    print(cache.describe())

    cache.release("B")
    print("\nRelease B. All blocks return to the pool:")
    print(cache.describe())


if __name__ == "__main__":
    main()

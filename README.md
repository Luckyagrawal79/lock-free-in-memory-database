# Lock-Free In-Memory Database

LFDB is a header-only C++20 database for data that changes often, like quotes and positions. A
price feed can update the bid and ask together while other threads read the last complete
quote. The database runs inside your process and reserves its memory up front, so writes never
have to resize the index. The data goes away when the process exits.

When you call `positions.get(42)`, [`Table<T>`](include/lfdb/table/table.hpp) uses a lock-free
hash index to find the right shard and slot. The slot holds a [block number and
generation](include/lfdb/memory/handle.hpp). If a reader pauses at block 17, generation 5, and
another thread frees that block, its generation advances to 6. The old lookup returns
`NotFound` even if the same key comes back. For updates in place, writers take turns on the
record. A reader accepts a copy only if the [sequence
counter](include/lfdb/concurrency/seqlock.hpp) is even and unchanged across the read.

[`KvStore`](include/lfdb/kv/kv_store.hpp) handles values that can change size. A writer
prepares the new bytes separately, then swaps them in with compare-and-swap. The [epoch
manager](include/lfdb/memory/ebr.hpp) tracks active readers through their sessions and waits
until they're done before recycling the old bytes. The shell also lets you update a key only if
its version still matches. In the example below, the first update moves the quote to version 1,
so the second update using version 0 fails.

## Build and run

- macOS or Linux on ARM64 or x86-64
- CMake 3.21 or newer and a C++20 compiler such as Clang or GCC

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/lfdb-cli --script tools/demo.lfdb
```

## Inside the [demo](tools/demo.lfdb)

```text
lfdb> put AAPL.bid 189.50
OK (inserted)
lfdb> get AAPL.bid
"189.50"  (version 0, 6 bytes)
lfdb> cas AAPL.bid 0 189.55
OK (version 1)
lfdb> cas AAPL.bid 0 189.60
CONFLICT (version is now 1)
```

- `race position 4 250000` starts four workers at a shared count of 120. The expected result is `1,000,120 (exact)`.
- Run `./build/lfdb-cli` to try the commands yourself. Type `help` for the full list.

## Using LFDB in C++

- Add the LFDB directory with `add_subdirectory` and link your target to `lfdb::lfdb`.
- The example adds 10 to position 42 in one atomic update.

```cpp
#include <cstdint>
#include "lfdb/table/table.hpp"

struct Position {
    std::int64_t quantity;
};

int main() {
    lfdb::DatabaseConfig config;
    config.max_records = 10'000;
    auto table = lfdb::Table<Position>::create(config);
    if (!table) return 1;

    auto& positions = table.value();
    if (positions.insert(42, Position{100}) != lfdb::Status::Ok) return 1;
    auto status = positions.fetch_add(42, &Position::quantity, std::int64_t{10});
    if (status != lfdb::Status::Ok) return 1;

    auto position = positions.get(42);
    return position && position.value().quantity == 110 ? 0 : 1;
}
```

## Capacity limits

- Set [capacity](include/lfdb/core/config.hpp) for the distinct keys you expect over the store's lifetime. An erased key keeps its index slot, so a stream of new order IDs can eventually fill a shard.
- `Table<T>` uses 64-bit keys and reserves `UINT64_MAX`. Records must be trivially copyable, a multiple of eight bytes in size and aligned to at most eight bytes.
- `KvStore` allows keys up to 256 bytes by default and values up to 4 KiB. Open one session per thread and close it before destroying the store. The 17-bit version wraps after 131,072 changes to a key.

#pragma once

#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "lfdb/concurrency/spin_barrier.hpp"
#include "lfdb/kv/kv_store.hpp"

namespace lfdb::cli {

// Each shell holds one session for its lifetime.
class Shell {
 public:
  /// The store must outlive the shell. Throws if all sessions are in use.
  Shell(KvStore& kv, const DatabaseConfig& config, std::ostream& out)
      : kv_(kv), config_(config), out_(out), session_(open(kv)) {}

  /// Return false on quit or exit.
  bool execute(std::string_view line) {
    line = trim(line);
    if (line.empty() || line.front() == '#') return true;
    const std::string_view cmd = next_word(line);
    if (cmd == "quit" || cmd == "exit") return false;
    if (cmd == "help") return help();
    if (cmd == "put") return put(line, Mode::Upsert);
    if (cmd == "insert") return put(line, Mode::Insert);
    if (cmd == "replace") return put(line, Mode::Replace);
    if (cmd == "get") return get(line);
    if (cmd == "del") return del(line);
    if (cmd == "incr") return incr(line);
    if (cmd == "cas") return cas(line);
    if (cmd == "fill") return fill(line);
    if (cmd == "race") return race(line);
    if (cmd == "stats") return stats();
    out_ << "ERR unknown command '" << cmd << "' (try: help)\n";
    return true;
  }

 private:
  enum class Mode { Upsert, Insert, Replace };

  static KvStore::Session open(KvStore& kv) {
    Result<KvStore::Session> s = kv.open_session();
    if (!s) throw std::runtime_error("lfdb-cli: no free session seat");
    return std::move(s).value();
  }

  static std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
    return s;
  }

  // Leave the rest of the line intact so values can contain spaces.
  static std::string_view next_word(std::string_view& s) {
    s = trim(s);
    const std::size_t end = s.find_first_of(" \t");
    const std::string_view w = s.substr(0, end);
    s = end == std::string_view::npos ? std::string_view{} : trim(s.substr(end));
    return w;
  }

  template <typename Int>
  static bool parse_int(std::string_view s, Int& out) {
    if (s.empty()) return false;
    const char* first = s.data();
    if (s.front() == '+') {
      if (s.size() == 1 || s[1] == '-') return false;
      ++first;  // from_chars rejects a leading '+'.
    }
    const auto [p, ec] = std::from_chars(first, s.data() + s.size(), out);
    return ec == std::errc{} && p == s.data() + s.size();
  }

  template <typename Int>
  static std::string group(Int n) {
    std::string s = std::to_string(n);
    const int first_digit = s.front() == '-' ? 1 : 0;
    for (int i = static_cast<int>(s.size()) - 3; i > first_digit; i -= 3)
      s.insert(static_cast<std::size_t>(i), ",");
    return s;
  }

  void print_value(std::string_view v) {
    out_ << '"';
    for (const char ch : v) {
      const auto u = static_cast<unsigned char>(ch);
      if (ch == '"' || ch == '\\') {
        out_ << '\\' << ch;
      } else if (u >= 0x20 && u < 0x7F) {
        out_ << ch;
      } else {
        char buf[8];
        std::snprintf(buf, sizeof buf, "\\x%02x", u);
        out_ << buf;
      }
    }
    out_ << '"';
  }

  bool error(Status s) {
    out_ << "ERR " << to_string(s) << '\n';
    return true;
  }

  bool help() {
    out_ << "Commands (KEY is one word, VALUE is the rest of the line):\n"
            "  put KEY VALUE         insert or replace\n"
            "  insert KEY VALUE      insert only (ERR AlreadyExists if present)\n"
            "  replace KEY VALUE     replace only (ERR NotFound if absent)\n"
            "  get KEY               value and its version\n"
            "  del KEY               remove\n"
            "  incr KEY [DELTA]      atomic add to an integer value (copy-on-write; created at 0)\n"
            "  cas KEY VERSION VALUE write only if the version is still VERSION\n"
            "  fill N [PREFIX] [BYTES]  insert or replace N keys starting at PREFIX0\n"
            "  race KEY THREADS N    THREADS threads each incr KEY N times: must sum exactly\n"
            "  stats                 sizes, memory and reclamation counters\n"
            "  help, quit\n";
    return true;
  }

  bool put(std::string_view args, Mode mode) {
    const std::string_view key = next_word(args);
    if (key.empty()) return error(Status::InvalidArgument);
    Status st = Status::Ok;
    bool inserted = false;
    switch (mode) {
      case Mode::Upsert: st = kv_.upsert(session_, key, args, &inserted); break;
      case Mode::Insert: st = kv_.insert(session_, key, args); inserted = true; break;
      case Mode::Replace: st = kv_.put(session_, key, args); break;
    }
    if (st != Status::Ok) return error(st);
    out_ << (inserted ? "OK (inserted)\n" : "OK (replaced)\n");
    return true;
  }

  bool get(std::string_view args) {
    const std::string_view key = next_word(args);
    if (key.empty() || !args.empty()) return error(Status::InvalidArgument);
    std::uint32_t version = 0;
    const Status st = kv_.get(session_, key, buf_, &version);
    if (st == Status::NotFound) {
      out_ << "(nil)\n";
      return true;
    }
    if (st != Status::Ok) return error(st);
    print_value(buf_.view());
    out_ << "  (version " << version << ", " << buf_.size << " bytes)\n";
    return true;
  }

  bool del(std::string_view args) {
    const std::string_view key = next_word(args);
    if (key.empty() || !args.empty()) return error(Status::InvalidArgument);
    const Status st = kv_.erase(session_, key);
    if (st == Status::NotFound) {
      out_ << "(not found)\n";
      return true;
    }
    if (st != Status::Ok) return error(st);
    out_ << "OK\n";
    return true;
  }

  Status increment(KvStore::Session& s, std::string_view key, std::int64_t delta, std::int64_t* result) {
    for (;;) {
      std::int64_t now = 0;
      Status failure = Status::InvalidArgument;
      const Status st = kv_.update(s, key, [&](std::string_view cur, ValueBuffer& next) {
        std::int64_t v = 0;
        if (!parse_int(cur, v)) return false;
        if (__builtin_add_overflow(v, delta, &now)) {
          failure = Status::ValueTooLarge;
          return false;
        }
        const auto [p, ec] = std::to_chars(reinterpret_cast<char*>(next.bytes),
                                           reinterpret_cast<char*>(next.bytes) + ValueBuffer::kCapacity, now);
        next.size = static_cast<std::size_t>(p - reinterpret_cast<char*>(next.bytes));
        return ec == std::errc{};
      });
      if (st == Status::NotFound) {
        // Another worker may create the key before we do. Either way, retry the add.
        const Status ins = kv_.insert(s, key, "0");
        if (ins != Status::Ok && ins != Status::AlreadyExists) return ins;
        continue;
      }
      if (st == Status::Conflict) return failure;
      if (st == Status::Ok && result != nullptr) *result = now;
      return st;
    }
  }

  bool incr(std::string_view args) {
    const std::string_view key = next_word(args);
    if (key.empty()) return error(Status::InvalidArgument);
    std::int64_t delta = 1;
    if (!args.empty() && !parse_int(args, delta)) return error(Status::InvalidArgument);
    std::int64_t now = 0;
    const Status st = increment(session_, key, delta, &now);
    if (st == Status::InvalidArgument) {
      out_ << "ERR value is not an integer\n";
      return true;
    }
    if (st != Status::Ok) return error(st);
    out_ << "(integer) " << now << '\n';
    return true;
  }

  bool cas(std::string_view args) {
    const std::string_view key = next_word(args);
    std::uint32_t expected = 0;
    if (!parse_int(next_word(args), expected)) return error(Status::InvalidArgument);
    std::uint32_t current = 0;
    const Status st = kv_.compare_and_set(session_, key, expected, args, &current);
    if (st == Status::Conflict) {
      out_ << "CONFLICT (version is now " << current << ")\n";
      return true;
    }
    if (st != Status::Ok) return error(st);
    out_ << "OK (version " << ((expected + 1) & ((1U << 17) - 1)) << ")\n";
    return true;
  }

  bool fill(std::string_view args) {
    std::uint64_t n = 0;
    if (!parse_int(next_word(args), n)) return error(Status::InvalidArgument);
    std::string prefix(next_word(args));
    if (prefix.empty()) prefix = "key";
    std::size_t bytes = 16;
    if (!args.empty() && !parse_int(args, bytes)) return error(Status::InvalidArgument);
    if (bytes > config_.max_value_bytes) return error(Status::ValueTooLarge);
    const std::string value(bytes, 'v');
    std::string key = prefix;
    std::uint64_t done = 0;
    Status st = Status::Ok;
    const auto t0 = std::chrono::steady_clock::now();
    for (; done < n; ++done) {
      key.resize(prefix.size());
      key += std::to_string(done);
      st = kv_.upsert(session_, key, value);
      if (st != Status::Ok) break;
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    out_ << "filled " << group(done) << " keys";
    if (done > 0 && s > 0) out_ << " in " << static_cast<std::uint64_t>(s * 1e3) << " ms";
    if (st != Status::Ok) out_ << ", stopped: " << to_string(st);
    out_ << '\n';
    return true;
  }

  bool race(std::string_view args) {
    const std::string key(next_word(args));
    unsigned threads = 0;
    std::uint64_t n = 0;
    if (key.empty() || !parse_int(next_word(args), threads) || !parse_int(args, n) || threads == 0)
      return error(Status::InvalidArgument);
    // The shell already holds one session.
    if (threads >= config_.max_threads) return error(Status::TooManyThreads);

    // Reading the counter must leave its version alone.
    auto read_counter = [&](std::int64_t& value) {
      const Status st = kv_.get(session_, key, buf_);
      if (st != Status::Ok) return st;
      return parse_int(buf_.view(), value) ? Status::Ok : Status::InvalidArgument;
    };
    std::int64_t start = 0;
    const Status initial = read_counter(start);
    if (initial != Status::Ok && initial != Status::NotFound) return error(initial);
    std::uint64_t total = 0;
    std::int64_t expected = 0;
    if (__builtin_mul_overflow(threads, n, &total) || __builtin_add_overflow(start, total, &expected))
      return error(Status::ValueTooLarge);
    if (initial == Status::NotFound) {
      if (const Status st = kv_.insert(session_, key, "0"); st != Status::Ok) return error(st);
    }

    SpinBarrier go(threads);
    std::atomic<std::uint64_t> retries{0};
    std::atomic<int> failures{0};
    std::vector<std::thread> pool;
    const auto t0 = std::chrono::steady_clock::now();
    for (unsigned t = 0; t < threads; ++t) {
      pool.emplace_back([&] {
        Result<KvStore::Session> s = kv_.open_session();
        if (!s) {
          failures.fetch_add(1);
          // The other workers still need this arrival to clear the barrier.
          go.arrive_and_wait();
          return;
        }
        const OpStats before = tl_op_stats;
        go.arrive_and_wait();
        for (std::uint64_t i = 0; i < n; ++i) {
          Status st = Status::Ok;
          // A stalled write made no change, so retrying cannot count it twice.
          while ((st = increment(s.value(), key, 1, nullptr)) == Status::ReclaimStalled) std::this_thread::yield();
          if (st != Status::Ok) failures.fetch_add(1);
        }
        retries.fetch_add(tl_op_stats.cas_failures - before.cas_failures);
      });
    }
    for (std::thread& th : pool) th.join();
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::int64_t end = 0;
    if (const Status st = read_counter(end); st != Status::Ok) return error(st);
    out_ << threads << " threads x " << group(n) << " increments: expected " << group(expected) << ", got "
         << group(end) << (end == expected && failures.load() == 0 ? " (exact)" : " (MISMATCH)")
         << ", " << group(retries.load()) << " CAS retries, "
         << static_cast<std::uint64_t>(static_cast<double>(total) / secs / 1e3) << "k incr/s\n";
    return true;
  }

  bool stats() {
    const IndexLayout& l = kv_.index_layout();
    const EpochManager::SeatStats& e = session_.stats();
    out_ << "live keys          " << group(kv_.count_live()) << '\n'
         << "index              " << l.shard_count << " shards x " << group(l.slots_per_shard) << " slots\n"
         << "value bytes in use " << group(kv_.value_bytes_in_use()) << "  (64-byte granules, incl. retired)\n"
         << "key arena used     " << group(kv_.key_arena_bytes_used()) << '\n'
         << "reserved           " << group(kv_.reserved_bytes()) << " bytes\n"
         << "this session       retired " << e.retired << ", reclaimed " << e.reclaimed << ", bags sealed "
         << e.seals << ", epoch advances " << e.advances << ", stalls " << e.stalls << '\n';
    return true;
  }

  KvStore& kv_;
  DatabaseConfig config_;
  std::ostream& out_;
  KvStore::Session session_;
  ValueBuffer buf_;
};

}  // namespace lfdb::cli

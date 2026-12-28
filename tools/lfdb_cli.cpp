#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>

#include <unistd.h>

#include "lfdb/kv/kv_store.hpp"
#include "lfdb_shell.hpp"

namespace {

[[noreturn]] void usage(const char* why = nullptr) {
  if (why) std::fprintf(stderr, "lfdb-cli: %s\n", why);
  std::fputs("usage: lfdb-cli [--records N] [--threads N] [--value-mb MB] [--key-mb MB]\n"
             "                [--memory-mb MB] [--script FILE]\n",
             why ? stderr : stdout);
  std::exit(why ? 2 : 0);
}

std::size_t parse_size(std::string_view s, const std::string& flag, unsigned shift = 0) {
  std::size_t value = 0;
  const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), value);
  if (ec != std::errc{} || end != s.data() + s.size() ||
      value > (std::numeric_limits<std::size_t>::max() >> shift))
    usage(("invalid size for " + flag).c_str());
  return value << shift;
}

double gib(std::size_t bytes) { return static_cast<double>(bytes) / static_cast<double>(1ULL << 30); }

}  // namespace

int main(int argc, char** argv) {
  lfdb::DatabaseConfig config;
  config.max_records = 1'000'000;
  config.max_threads = 16;
  lfdb::KvOptions options;
  std::string script;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() -> const char* {
      if (i + 1 >= argc) usage(("missing value for " + a).c_str());
      return argv[++i];
    };
    if (a == "--records") config.max_records = parse_size(value(), a);
    else if (a == "--threads") config.max_threads = parse_size(value(), a);
    else if (a == "--value-mb") options.value_pool_bytes = parse_size(value(), a, 20);
    else if (a == "--key-mb") options.key_arena_bytes = parse_size(value(), a, 20);
    else if (a == "--memory-mb") config.memory_limit_bytes = parse_size(value(), a, 20);
    else if (a == "--script") script = value();
    else if (a == "--help" || a == "-h") usage();
    else usage(("unknown option " + a).c_str());
  }

  if (const auto check = lfdb::validate(config); !check.ok()) usage(check.reason.data());

  // Keep the estimate available even if creation fails.
  const lfdb::KvMemoryPlan plan = lfdb::KvStore::plan(config, options);
  lfdb::Result<lfdb::KvStore> kv = lfdb::KvStore::create(config, options);
  if (!kv) {
    std::fprintf(stderr, "lfdb-cli: cannot create the store: %s (plan: %.2f GiB)\n",
                 std::string(lfdb::to_string(kv.status())).c_str(), gib(plan.total_bytes));
    return 1;
  }

  std::ifstream file;
  if (!script.empty()) {
    file.open(script);
    if (!file) usage(("cannot open " + script).c_str());
  }
  std::istream& in = script.empty() ? std::cin : file;
  const bool interactive = script.empty() && isatty(STDIN_FILENO) != 0;

  if (interactive) {
    std::printf("lfdb-cli: in-memory KvStore, %zu records, %zu sessions, %.2f GiB reserved "
                "(index %.2f, keys %.2f, values %.2f).\nType 'help' for commands.\n",
                config.max_records, config.max_threads, gib(plan.total_bytes), gib(plan.index_bytes),
                gib(plan.key_arena_bytes), gib(plan.value_pool_bytes));
  }

  lfdb::cli::Shell shell(kv.value(), config, std::cout);
  std::string line;
  while (true) {
    if (interactive) {
      std::cout << "lfdb> " << std::flush;
    }
    if (!std::getline(in, line)) break;
    // Echo scripted commands so each reply has some context.
    if (!interactive && !line.empty() && line.front() != '#') std::cout << "> " << line << '\n';
    if (!shell.execute(line)) break;
  }
  return 0;
}

#include "tier/host/disk.h"

#include "core/host/math.h"
#include "core/host/os.h"
#include "core/host/perf.h"
#include "tier/host/prefix.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace seppia::tier::disk {
namespace {

constexpr std::array<char, 4> k_magic = {'S', 'P', 'K', 'V'};
constexpr uint32_t k_version = 1;
constexpr std::size_t k_header_bytes = 80;
constexpr uint64_t k_max_tokens = uint64_t{1} << 22;
constexpr uint64_t k_max_drafter_context_tokens = uint64_t{1} << 20;

struct FileHeader {
    Fingerprint fingerprint{};
    uint64_t token_count = 0;
    uint64_t drafter_context_count = 0;
    uint64_t payload_bytes = 0;
    uint64_t last_used_tick = 0;
};

template <class T>
void write_le(std::byte* dst, T v) noexcept {
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        dst[i] = static_cast<std::byte>((v >> (i * 8)) & 0xFFu);
    }
}

template <class T>
T read_le(const std::byte* src) noexcept {
    T v = 0;
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        v |= static_cast<T>(std::to_integer<uint8_t>(src[i])) << (i * 8);
    }
    return v;
}

std::array<std::byte, k_header_bytes> encode_header(const FileHeader& h) noexcept {
    std::array<std::byte, k_header_bytes> buf{};
    std::memcpy(buf.data(), k_magic.data(), 4);
    write_le<uint32_t>(buf.data() + 4, k_version);
    write_le<uint64_t>(buf.data() + 8, h.fingerprint.model_hash);
    write_le<uint64_t>(buf.data() + 16, h.fingerprint.policy_hash);
    write_le<uint64_t>(buf.data() + 24, h.fingerprint.edit_hash);
    write_le<uint64_t>(buf.data() + 32, h.fingerprint.drafter_hash);
    write_le<uint32_t>(buf.data() + 40, static_cast<uint32_t>(h.fingerprint.kv_format));
    write_le<uint32_t>(buf.data() + 44, h.fingerprint.layout_version);
    write_le<uint64_t>(buf.data() + 48, h.token_count);
    write_le<uint64_t>(buf.data() + 56, h.drafter_context_count);
    write_le<uint64_t>(buf.data() + 64, h.payload_bytes);
    write_le<uint64_t>(buf.data() + 72, h.last_used_tick);
    return buf;
}

std::optional<FileHeader> decode_header(std::span<const std::byte, k_header_bytes> buf) noexcept {
    if (std::memcmp(buf.data(), k_magic.data(), 4) != 0) return std::nullopt;
    if (read_le<uint32_t>(buf.data() + 4) != k_version) return std::nullopt;

    FileHeader h{};
    h.fingerprint.model_hash = read_le<uint64_t>(buf.data() + 8);
    h.fingerprint.policy_hash = read_le<uint64_t>(buf.data() + 16);
    h.fingerprint.edit_hash = read_le<uint64_t>(buf.data() + 24);
    h.fingerprint.drafter_hash = read_le<uint64_t>(buf.data() + 32);
    h.fingerprint.kv_format = static_cast<kv::Format>(read_le<uint32_t>(buf.data() + 40));
    h.fingerprint.layout_version = read_le<uint32_t>(buf.data() + 44);
    h.token_count = read_le<uint64_t>(buf.data() + 48);
    h.drafter_context_count = read_le<uint64_t>(buf.data() + 56);
    h.payload_bytes = read_le<uint64_t>(buf.data() + 64);
    h.last_used_tick = read_le<uint64_t>(buf.data() + 72);
    return h;
}

uint64_t hash_tokens(std::span<const int32_t> tokens) noexcept {
    uint64_t h = math::fnv1a64(tokens.data(), tokens.size() * sizeof(int32_t));
    return math::hash_combine(h, static_cast<uint64_t>(tokens.size()));
}

bool write_atomic(const std::filesystem::path& file_path, const FileHeader& hdr,
                  const Entry& entry, std::span<const std::byte> blob) {
    const std::filesystem::path tmp_path = os::unique_temp_path(file_path);

    auto cleanup = [&]() noexcept {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
    };

    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) return false;

    const auto raw_hdr = encode_header(hdr);
    out.write(reinterpret_cast<const char*>(raw_hdr.data()), static_cast<std::streamsize>(raw_hdr.size()));
    if (!entry.tokens.empty()) {
        out.write(reinterpret_cast<const char*>(entry.tokens.data()),
                  static_cast<std::streamsize>(entry.tokens.size() * sizeof(int32_t)));
    }
    if (!entry.drafter_context.empty()) {
        out.write(reinterpret_cast<const char*>(entry.drafter_context.data()),
                  static_cast<std::streamsize>(entry.drafter_context.size() * sizeof(int32_t)));
    }
    if (!blob.empty()) {
        out.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
    }
    out.flush();
    out.close();
    if (!out.good()) {
        cleanup();
        return false;
    }

    try {
        os::atomic_replace(tmp_path, file_path, true);
    } catch (const std::exception&) {
        cleanup();
        return false;
    }
    return true;
}

class DiskStore final : public Store {
  public:
    DiskStore(std::filesystem::path dir, std::size_t budget_bytes, Fingerprint fingerprint)
        : dir_(std::move(dir)), budget_bytes_(budget_bytes), fingerprint_(fingerprint) {
        if (dir_.empty()) {
            throw std::invalid_argument("tier::disk::open: directory path must not be empty");
        }
        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        if (ec) {
            throw std::runtime_error("tier::disk::open: failed to create directory " +
                                     dir_.string() + ": " + ec.message());
        }
        scan_existing();
    }

    Kind kind() const noexcept override { return Kind::disk; }

    std::optional<PrefixMatch> find_prefix(std::span<const int32_t> prompt,
                                           int min_tokens, bool allow_equal) const override {
        std::lock_guard lock(mu_);
        return find_longest_prefix(slots_, prompt, min_tokens, Location::disk, allow_equal);
    }

    std::shared_ptr<const Meta> meta(uint64_t id) const override {
        std::lock_guard lock(mu_);
        for (const Slot& s : slots_) {
            if (s.id == id) return s.meta;
        }
        return nullptr;
    }

    std::optional<uint64_t> park(Entry, std::span<const ConstDeviceSpan>, Stream) override {
        throw std::runtime_error("tier::disk::park: CUDA device transfer requires CUDA tier wrapper");
    }

    bool restore(uint64_t, std::span<const DeviceSpan>, Stream) override {
        throw std::runtime_error("tier::disk::restore: CUDA device transfer requires CUDA tier wrapper");
    }

    std::optional<uint64_t> park_bytes(Entry entry, std::span<const std::byte> blob) override {
        std::lock_guard lock(mu_);
        if (blob.size() > budget_bytes_) return std::nullopt;

        const std::filesystem::path target = entry_path(entry.tokens);
        for (std::size_t i = slots_.size(); i > 0; --i) {
            const std::size_t idx = i - 1;
            const bool same_path = slots_[idx].file_path == target;
            if (same_path || is_superseded_by(slots_[idx].meta->entry.tokens, entry.tokens)) {
                erase_at_locked(idx, !same_path);
            }
        }

        while (used_bytes_ + blob.size() > budget_bytes_) {
            if (!evict_lru_locked()) return std::nullopt;
        }

        const uint64_t tick = ++clock_;
        FileHeader hdr{};
        hdr.fingerprint = fingerprint_;
        hdr.token_count = static_cast<uint64_t>(entry.tokens.size());
        hdr.drafter_context_count = static_cast<uint64_t>(entry.drafter_context.size());
        hdr.payload_bytes = static_cast<uint64_t>(blob.size());
        hdr.last_used_tick = tick;

        if (!write_atomic(target, hdr, entry, blob)) return std::nullopt;

        const uint64_t payload_offset =
            k_header_bytes + entry.tokens.size() * sizeof(int32_t) +
            entry.drafter_context.size() * sizeof(int32_t);
        const uint64_t id = next_id_++;
        auto m = std::make_shared<const Meta>(Meta{
            id,
            std::move(entry),
            blob.size(),
            Location::disk,
        });
        slots_.push_back(Slot{id, target, payload_offset, tick, std::move(m)});
        used_bytes_ += blob.size();
        return id;
    }

    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
        std::lock_guard lock(mu_);
        const auto it = std::find_if(slots_.begin(), slots_.end(),
                                     [id](const Slot& s) { return s.id == id; });
        if (it == slots_.end()) return false;
        if (out_blob.size() != it->meta->payload_bytes) {
            throw std::invalid_argument(
                "tier::disk::restore_bytes: out_blob size mismatch payload_bytes");
        }

        if (!out_blob.empty()) {
            std::ifstream in(it->file_path, std::ios::binary);
            if (!in.is_open()) {
                erase_at_locked(static_cast<std::size_t>(it - slots_.begin()), false);
                return false;
            }
            in.seekg(static_cast<std::streamoff>(it->payload_offset_bytes), std::ios::beg);
            in.read(reinterpret_cast<char*>(out_blob.data()),
                    static_cast<std::streamsize>(out_blob.size()));
            if (!in.good() || static_cast<std::size_t>(in.gcount()) != out_blob.size()) {
                erase_at_locked(static_cast<std::size_t>(it - slots_.begin()), true);
                return false;
            }
        }

        it->last_used_tick = ++clock_;
        std::error_code ec;
        std::filesystem::last_write_time(
            it->file_path, std::filesystem::file_time_type::clock::now(), ec);
        return true;
    }

    void remove(uint64_t id) override {
        std::lock_guard lock(mu_);
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].id == id) {
                erase_at_locked(i, true);
                return;
            }
        }
    }

    void clear() override {
        std::lock_guard lock(mu_);
        for (const Slot& s : slots_) {
            std::error_code ec;
            std::filesystem::remove(s.file_path, ec);
        }
        slots_.clear();
        used_bytes_ = 0;
    }

    Stats stats() const override {
        std::lock_guard lock(mu_);
        Stats s{};
        s.disk = Usage{static_cast<int>(slots_.size()), used_bytes_, budget_bytes_};
        return s;
    }

  private:
    struct Slot {
        uint64_t id = 0;
        std::filesystem::path file_path;
        uint64_t payload_offset_bytes = 0;
        uint64_t last_used_tick = 0;
        std::shared_ptr<const Meta> meta;
    };

    struct LoadedEntry {
        std::filesystem::path file_path;
        uint64_t payload_offset_bytes = 0;
        std::size_t payload_bytes = 0;
        uint64_t header_tick = 0;
        int64_t mtime_ticks = 0;
        Entry entry;
    };

    std::filesystem::path entry_path(std::span<const int32_t> tokens) const {
        return dir_ / (os::hex_u64(fingerprint_.model_hash) + "_" + os::hex_u64(hash_tokens(tokens)) + ".kv");
    }

    void erase_at_locked(std::size_t idx, bool unlink_file) {
        const std::size_t bytes = slots_[idx].meta ? slots_[idx].meta->payload_bytes : 0;
        const std::filesystem::path p = std::move(slots_[idx].file_path);
        slots_.erase(slots_.begin() + static_cast<std::ptrdiff_t>(idx));
        used_bytes_ -= bytes;
        if (unlink_file) {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    }

    bool evict_lru_locked() {
        if (slots_.empty()) return false;
        std::size_t best = 0;
        for (std::size_t i = 1; i < slots_.size(); ++i) {
            if (slots_[i].last_used_tick < slots_[best].last_used_tick) best = i;
        }
        erase_at_locked(best, true);
        perf::state().note("tier_disk_lru_evict", "disk KV parking evicted LRU conversation");
        return true;
    }

    std::optional<LoadedEntry> inspect_file(const std::filesystem::path& p) const {
        std::error_code ec;
        const uint64_t file_bytes = std::filesystem::file_size(p, ec);
        if (ec || file_bytes < k_header_bytes) return std::nullopt;

        std::ifstream in(p, std::ios::binary);
        if (!in.is_open()) return std::nullopt;

        std::array<std::byte, k_header_bytes> raw_hdr{};
        in.read(reinterpret_cast<char*>(raw_hdr.data()), static_cast<std::streamsize>(raw_hdr.size()));
        if (!in.good()) return std::nullopt;

        const auto hdr = decode_header(raw_hdr);
        if (!hdr.has_value() || hdr->fingerprint != fingerprint_) return std::nullopt;
        if (hdr->token_count > k_max_tokens || hdr->drafter_context_count > k_max_drafter_context_tokens) {
            return std::nullopt;
        }

        const uint64_t tok_bytes = hdr->token_count * sizeof(int32_t);
        const uint64_t draft_bytes = hdr->drafter_context_count * sizeof(int32_t);
        const uint64_t payload_offset = k_header_bytes + tok_bytes + draft_bytes;
        if (payload_offset > file_bytes || hdr->payload_bytes != file_bytes - payload_offset) {
            return std::nullopt;
        }

        Entry entry{};
        entry.tokens.resize(static_cast<std::size_t>(hdr->token_count));
        if (tok_bytes > 0) {
            in.read(reinterpret_cast<char*>(entry.tokens.data()), static_cast<std::streamsize>(tok_bytes));
            if (!in.good()) return std::nullopt;
        }
        entry.drafter_context.resize(static_cast<std::size_t>(hdr->drafter_context_count));
        if (draft_bytes > 0) {
            in.read(reinterpret_cast<char*>(entry.drafter_context.data()),
                    static_cast<std::streamsize>(draft_bytes));
            if (!in.good()) return std::nullopt;
        }

        const auto mtime = std::filesystem::last_write_time(p, ec);
        const int64_t mtime_ticks = ec ? 0 : static_cast<int64_t>(mtime.time_since_epoch().count());

        return LoadedEntry{
            p,
            payload_offset,
            static_cast<std::size_t>(hdr->payload_bytes),
            hdr->last_used_tick,
            mtime_ticks,
            std::move(entry),
        };
    }

    void scan_existing() {
        std::error_code ec;
        std::vector<LoadedEntry> found;
        for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            const std::filesystem::path p = entry.path();
            const std::string name = p.filename().string();
            if (name.find(".tmp.") != std::string::npos) {
                std::filesystem::remove(p, ec);
                continue;
            }
            if (p.extension() != ".kv") continue;
            if (auto item = inspect_file(p)) found.push_back(std::move(*item));
        }

        std::sort(found.begin(), found.end(), [](const LoadedEntry& a, const LoadedEntry& b) {
            if (a.mtime_ticks != b.mtime_ticks) return a.mtime_ticks < b.mtime_ticks;
            if (a.header_tick != b.header_tick) return a.header_tick < b.header_tick;
            return a.file_path.filename().string() < b.file_path.filename().string();
        });

        for (LoadedEntry& item : found) {
            const uint64_t id = next_id_++;
            const uint64_t tick = ++clock_;
            auto m = std::make_shared<const Meta>(Meta{
                id,
                std::move(item.entry),
                item.payload_bytes,
                Location::disk,
            });
            used_bytes_ += item.payload_bytes;
            slots_.push_back(Slot{id, std::move(item.file_path), item.payload_offset_bytes, tick,
                                  std::move(m)});
        }

        while (used_bytes_ > budget_bytes_) {
            if (!evict_lru_locked()) break;
        }
    }

    mutable std::mutex mu_;
    std::filesystem::path dir_;
    std::size_t budget_bytes_ = 0;
    Fingerprint fingerprint_{};
    std::size_t used_bytes_ = 0;
    uint64_t next_id_ = 1;
    uint64_t clock_ = 0;
    std::vector<Slot> slots_;
};

}

std::unique_ptr<Store> open(const std::filesystem::path& dir, std::size_t budget_bytes,
                            const Fingerprint& fingerprint) {
    return std::make_unique<DiskStore>(dir, budget_bytes, fingerprint);
}

std::optional<uint64_t> put(Store& store, Entry entry, std::span<const std::byte> blob) {
    return store.park_bytes(std::move(entry), blob);
}

bool get(Store& store, uint64_t id, std::span<std::byte> out_blob) {
    return store.restore_bytes(id, out_blob);
}

void evict(Store& store, uint64_t id) {
    store.remove(id);
}

}

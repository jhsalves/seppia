#include "tier/host/disk.h"
#include "tier/host/slab.h"
#include "test_support.h"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <vector>

namespace {

seppia::tier::Entry make_entry(std::initializer_list<int32_t> toks) {
    return seppia::tier::Entry{std::vector<int32_t>(toks), {}};
}

}  // namespace

int main() {
    return seppia::test::run("tier_host", [] {
    using namespace seppia::tier;

    Slab slab(1024, 256);

    const auto a = slab.alloc(make_entry({1, 2, 3}), 200);
    SEPPIA_TEST_CHECK(a.has_value());
    SEPPIA_TEST_CHECK(a->offset_bytes == 0);
    SEPPIA_TEST_CHECK(a->aligned_bytes == 256);

    const auto b = slab.alloc(make_entry({10, 20, 30}), 256);
    SEPPIA_TEST_CHECK(b.has_value());
    SEPPIA_TEST_CHECK(b->offset_bytes == 256);

    const auto c = slab.alloc(make_entry({100, 200, 300}), 256);
    SEPPIA_TEST_CHECK(c.has_value());
    SEPPIA_TEST_CHECK(c->offset_bytes == 512);
    SEPPIA_TEST_CHECK(slab.usage().slots_used == 3);
    SEPPIA_TEST_CHECK(slab.usage().used_bytes == 768);

    const auto freed_b = slab.free(b->id);
    SEPPIA_TEST_CHECK(freed_b.has_value());
    SEPPIA_TEST_CHECK(freed_b->id == b->id);

    const auto d = slab.alloc(make_entry({40, 50, 60}), 200);
    SEPPIA_TEST_CHECK(d.has_value());
    SEPPIA_TEST_CHECK(d->offset_bytes == 256);

    {
        const std::vector<int32_t> exact_prompt = {1, 2, 3};
        SEPPIA_TEST_CHECK(!slab.find_prefix(exact_prompt, 2).has_value());
        SEPPIA_TEST_CHECK(slab.find_prefix(exact_prompt, 2, true).has_value());

        const std::vector<int32_t> ext_prompt = {1, 2, 3, 4};
        const auto m = slab.find_prefix(ext_prompt, 2);
        SEPPIA_TEST_CHECK(m.has_value());
        SEPPIA_TEST_CHECK(m->id == a->id);
        SEPPIA_TEST_CHECK(m->matched_tokens == 3);

        SEPPIA_TEST_CHECK(!slab.find_prefix(ext_prompt, 4).has_value());
    }

    {
        std::vector<SlabEvicted> evicted;
        const auto a_ext = slab.alloc(make_entry({1, 2, 3, 4, 5}), 256, &evicted);
        SEPPIA_TEST_CHECK(a_ext.has_value());
        SEPPIA_TEST_CHECK(evicted.size() == 1);
        SEPPIA_TEST_CHECK(evicted[0].id == a->id);
        SEPPIA_TEST_CHECK(evicted[0].superseded);
        SEPPIA_TEST_CHECK(slab.meta(a->id) == nullptr);
        SEPPIA_TEST_CHECK(a_ext->offset_bytes == 0);
    }

    {
        const auto m_c = slab.meta(c->id);
        SEPPIA_TEST_CHECK(m_c != nullptr);
        slab.touch(c->id);

        std::vector<SlabEvicted> evicted;
        const auto big = slab.alloc(make_entry({7, 8, 9}), 512, &evicted);
        SEPPIA_TEST_CHECK(big.has_value());
        SEPPIA_TEST_CHECK(!evicted.empty());
        SEPPIA_TEST_CHECK(evicted[0].id == d->id);
        SEPPIA_TEST_CHECK(!evicted[0].superseded);
        SEPPIA_TEST_CHECK(slab.meta(c->id) != nullptr);
    }

    {
        const Usage before = slab.usage();
        Entry oversize{{9, 8, 7, 6}, {42, 43}};
        SEPPIA_TEST_CHECK(!slab.alloc(oversize, 2048).has_value());
        SEPPIA_TEST_EQ(oversize.tokens.size(), std::size_t{4});
        SEPPIA_TEST_EQ(oversize.tokens[0], 9);
        SEPPIA_TEST_EQ(oversize.drafter_context.size(), std::size_t{2});
        SEPPIA_TEST_EQ(oversize.drafter_context[0], 42);
        SEPPIA_TEST_CHECK(slab.usage().slots_used == before.slots_used);
        SEPPIA_TEST_CHECK(slab.usage().used_bytes == before.used_bytes);

        namespace fs = std::filesystem;
        const fs::path spill_dir = fs::temp_directory_path() / "seppia_test_tier_spill";
        std::error_code ec;
        fs::remove_all(spill_dir, ec);
        {
            Fingerprint fp{};
            fp.model_hash = 0x1234u;
            fp.policy_hash = 0x5678u;
            auto disk = disk::open(spill_dir, 64 * 1024, fp);
            std::vector<std::byte> payload(2048, std::byte{0x5A});
            const auto disk_id = disk->park_bytes(std::move(oversize), payload);
            SEPPIA_TEST_CHECK(disk_id.has_value());
            const auto meta = disk->meta(*disk_id);
            SEPPIA_TEST_CHECK(meta != nullptr);
            SEPPIA_TEST_EQ(meta->entry.tokens.size(), std::size_t{4});
            SEPPIA_TEST_EQ(meta->entry.tokens[3], 6);
            SEPPIA_TEST_EQ(meta->entry.drafter_context.size(), std::size_t{2});
            SEPPIA_TEST_EQ(meta->entry.drafter_context[1], 43);
            std::vector<std::byte> restored(payload.size());
            SEPPIA_TEST_CHECK(disk->restore_bytes(*disk_id, restored));
            SEPPIA_TEST_CHECK(restored == payload);
        }
        fs::remove_all(spill_dir, ec);
    }

    const auto all_cleared = slab.clear();
    SEPPIA_TEST_CHECK(!all_cleared.empty());
    SEPPIA_TEST_CHECK(slab.usage().slots_used == 0);
    SEPPIA_TEST_CHECK(slab.usage().used_bytes == 0);

    });
}

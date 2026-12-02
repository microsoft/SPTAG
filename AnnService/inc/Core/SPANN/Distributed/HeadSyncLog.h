// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef _SPTAG_SPANN_DISTRIBUTED_HEADSYNCLOG_H_
#define _SPTAG_SPANN_DISTRIBUTED_HEADSYNCLOG_H_

#include "inc/Core/Common.h"
#include "inc/Helper/KeyValueIO.h"
#include "inc/Helper/Logging.h"
#include "inc/Core/SPANN/Distributed/DistributedProtocol.h"
#ifdef SPTAG_FAILURE_TESTS
#include "inc/FailureTestAPI.h"
#endif

#include <algorithm>
#include <boost/crc.hpp>
#include <atomic>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <map>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace SPTAG {
namespace SPANN {
namespace Distributed {

// HeadSyncLog: durable per-shard log of HeadSync entries in TiKV.
//
// Per the distributed design, the canonical source of truth for head
// topology changes is TiKV, not the in-memory broadcast.  Each shard
// (today: per owner node) holds:
//   * `hs/v/<shard>`           little-endian uint64 latest version
//   * `hs/e/<shard>/<verBE>`   serialized HeadSyncEntry payload
//   * `hs/c/<node>/<shard>`    little-endian uint64 applied version
//
// The single owning process stages the log and COW snapshot first. One
// raw Put of hs/v then makes both discoverable. Readers pin that version;
// concurrent appends cannot change pages reachable from a committed root.
//
// This header is intentionally self-contained; it does not depend on
// any SPANN searcher type.  ExtraDynamicSearcher wires it up by
// constructing one instance per layer-0 ExtraDynamicSearcher, calling
// Append() in BroadcastHeadSync, and supplying an ApplyFn callback for
// the reconciler.
class HeadSyncLog {
public:
    // Decoded entry returned by ReadSince. Carries the version so the
    // reconciler can advance its cursor strictly past it on success.
    struct VersionedEntry {
        std::uint64_t version;
        HeadSyncEntry entry;
    };

    using ApplyFn = std::function<bool(const VersionedEntry&)>;
    using Cursors = std::map<int, std::uint64_t>;
    using InstallFn = std::function<bool(const std::vector<VersionedEntry>&, const Cursors&, std::uint64_t)>;
    using PersistFn = std::function<bool(const std::vector<VersionedEntry>&, size_t)>;

    HeadSyncLog(std::shared_ptr<Helper::KeyValueIO> db,
                int nodeIndex,
                int reconcileIntervalMs = 2000)
        : m_db(std::move(db)),
          m_nodeIndex(nodeIndex),
          m_reconcileIntervalMs(reconcileIntervalMs),
          m_stop(false) {}

    ~HeadSyncLog() { Stop(); }

    // Sample one immutable materialization per owner, independent of any
    // previous machine's progress acknowledgements.
    bool ReadBaseCut(int shards, Cursors& cut, std::vector<VersionedEntry>& entries) const {
        for (int shard=0; shard<shards; ++shard) {
            uint64_t version;
            if (!ReadCounter(MakeVersionKey(shard),version)) return false;
            std::vector<VersionedEntry> state;
            if (version && !ReadSnapshot(shard,version,state,true)) return false;
            cut.emplace(shard,version);
            entries.insert(entries.end(),std::make_move_iterator(state.begin()),std::make_move_iterator(state.end()));
        }
        return true;
    }

    // Append a batch of entries to the given shard's log.  Returns the
    // version of the last written entry (>= 1 on success, 0 on failure).
    //
    // INVARIANT: a shard has exactly one writer -- the node that owns it.
    // Head topology changes for a head a peer owns are not written here;
    // they are routed to that owner (see ExtraDynamicSearcher::
    // PublishHeadSync), which then appends to its own shard.  That is what
    // makes the process-local m_appendMutex sufficient to serialize the
    // version bump, and what gives a per-head total order.
    std::uint64_t Append(int shard, std::vector<HeadSyncEntry>& entries) {
        if (!m_db || entries.empty() || shard < 0) return 0;
        std::lock_guard<std::mutex> lk(GetShardAppendMutex(shard));
        std::uint64_t base = 0;
        if (!ReadCounter(MakeVersionKey(shard), base) ||
            entries.size() > (std::numeric_limits<std::uint64_t>::max)() - base) return 0;
        std::vector<std::string> keys;
        std::vector<std::string> values;
        keys.reserve(entries.size());
        values.reserve(entries.size());
        std::uint64_t v = base;
        for (auto& e : entries) {
            if (e.headVID < 0 || e.m_layer != 0 ||
                (e.op != HeadSyncEntry::Op::Add && e.op != HeadSyncEntry::Op::Delete) ||
                ((e.op == HeadSyncEntry::Op::Add) != !e.headVector.empty()) ||
                e.headVector.size() > UINT32_MAX) return 0;
            ++v;
            e.m_shard = shard;
            keys.push_back(MakeEntryKey(shard, v));
            values.push_back(EncodeEntry(e));
        }
        auto ec = m_db->MultiPut(keys, values, kTimeout, nullptr);
        if (ec != ErrorCode::Success) {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                "HeadSyncLog::Append shard=%d entries=%zu MultiPut failed (%d)\n",
                shard, entries.size(), (int)ec);
            return 0;
        }
        if (!PublishSnapshot(shard, base, entries)) return 0;
        ec = m_db->Put(MakeVersionKey(shard),
                       EncodeUint64(v),
                       kTimeout, nullptr);
        if (ec != ErrorCode::Success) {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                "HeadSyncLog::Append shard=%d version Put failed (%d), entries durable but version lag\n",
                shard, (int)ec);
            // A lost reply is ambiguous. Never acknowledge or broadcast it
            // as a successful append. H1 request deduplication is separate.
            return 0;
        }
        return v;
    }

    // Read latest version that the shard publisher has advanced to.
    // Returns 0 if no version is published yet or on read failure.
    std::uint64_t GetLatestVersion(int shard) const { return LoadLatestVersion(shard); }

    // Read entries (cursor, latest], one at a time. Stops at the first
    // missing version (which indicates writer lag).
    std::vector<VersionedEntry> ReadSince(int shard,
                                          std::uint64_t cursor,
                                          std::uint64_t latest,
                                          size_t maxBatch = 256, bool* gap = nullptr) const {
        std::vector<VersionedEntry> out;
        if (gap) *gap = false;
        if (!m_db || cursor >= latest) return out;
        size_t want = std::min<size_t>(maxBatch,
            static_cast<size_t>(latest - cursor));
        std::vector<std::string> keys;
        keys.reserve(want);
        for (size_t i = 0; i < want; ++i) {
            keys.push_back(MakeEntryKey(shard, cursor + 1 + i));
        }
        std::vector<std::string> values;
        auto ec = m_db->MultiGet(keys, &values, kTimeout, nullptr);
        if (ec != ErrorCode::Success) {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Warning,
                "HeadSyncLog::ReadSince shard=%d MultiGet failed (%d)\n",
                shard, (int)ec);
            return out;
        }
        if (values.size() != want) return out;
        for (size_t i = 0; i < values.size(); ++i) {
            if (values[i].empty()) {
                // Batch APIs represent absence as an empty value. Confirm with
                // a point read: neither a malformed value nor an IO error is a gap.
                std::string confirm;
                if (gap && i == 0)
                    *gap = m_db->Get(keys[i], &confirm, kTimeout, nullptr) == ErrorCode::Key_NotFound;
                break;
            }
            VersionedEntry ve;
            ve.version = cursor + 1 + i;
            if (!DecodeEntry(values[i], ve.entry) || ve.entry.m_shard != shard) break;
            out.push_back(std::move(ve));
        }
        return out;
    }

    // Cursor I/O for a (node, shard) pair.
    std::uint64_t LoadCursor(int shard) const {
        if (!m_db) return 0;
        std::string out;
        auto ec = m_db->Get(MakeCursorKey(m_nodeIndex, shard), &out, kTimeout, nullptr);
        if (ec != ErrorCode::Success || out.size() < sizeof(std::uint64_t)) return 0;
        return DecodeUint64(out);
    }

    bool StoreCursor(int shard, std::uint64_t version) {
        if (!m_db) return false;
        auto ec = m_db->Put(MakeCursorKey(m_nodeIndex, shard),
                            EncodeUint64(version),
                            kTimeout, nullptr);
        return ec == ErrorCode::Success;
    }

    // Start a background reconciler that wakes every interval and, for
    // each known shard, fetches missing entries since the local cursor
    // and feeds them to `apply`. `apply` must be idempotent.
    void StartReconciler(std::vector<int> shards, ApplyFn apply, InstallFn install = {},
                         Cursors loaded = {}, PersistFn persist = {}) {
        if (m_reconciler.joinable()) return;
        std::lock_guard<std::mutex> guard(m_replayMutex);
        m_shards = std::move(shards);
        m_apply = std::move(apply);
        m_install = std::move(install);
        m_persist = std::move(persist);
        m_applied = std::move(loaded);
        m_stop = false;
        m_reconciler = std::thread([this]() { ReconcileLoop(); });
    }

    void ReconcileShard(int shard) {
        std::lock_guard<std::mutex> lk(m_replayMutex);
        if (!m_apply || shard < 0) return;
        std::uint64_t cursor = 0;
        if (m_install) cursor = m_applied[shard];
        else if (!ReadCounter(MakeCursorKey(m_nodeIndex, shard), cursor)) return;
        while (true) {
            std::uint64_t latest = 0;
            if (!ReadCounter(MakeVersionKey(shard), latest)) return;
            if (latest < cursor) return;
            if (latest == cursor) {
                // A crash can separate the local generation commit from its
                // TiKV progress acknowledgement. The latter is not a replay floor.
                if (m_install && cursor && !m_acknowledged.count(shard) &&
                    StoreCursor(shard, cursor)) m_acknowledged[shard] = cursor;
                return;
            }
            bool gap = false;
            auto entries = ReadSince(shard, cursor, latest, 256, &gap);
            if (entries.empty()) {
                if (!gap || !m_install) return;
                std::vector<VersionedEntry> state;
                if (!ReadSnapshot(shard, latest, state)) return;
                auto cut = m_applied;
                cut[shard] = latest;
                if (!m_install(state, cut, latest)) return;
                m_applied.swap(cut);
                cursor = latest;
                m_acknowledged.erase(shard);
                if (!StoreCursor(shard, cursor)) return;
                m_acknowledged[shard] = cursor;
                continue;
            }
            std::uint64_t advanced = cursor;
            for (const auto& ve : entries) {
                if (!m_apply(ve)) break;
                advanced = ve.version;
            }
            if (advanced == cursor) return;
            if (m_persist && !m_persist(entries, static_cast<size_t>(advanced-cursor))) return;
            m_applied[shard] = advanced;
            m_acknowledged.erase(shard);
            if (!StoreCursor(shard, advanced)) return;
            m_acknowledged[shard] = advanced;
#ifdef SPTAG_FAILURE_TESTS
            FailureTest::Hit("headsync.cursor-stored", advanced);
#endif
            cursor = advanced;
            if (advanced != entries.back().version) return;
        }
    }

    void Stop() {
        {
            std::lock_guard<std::mutex> lk(m_cvMutex);
            m_stop = true;
        }
        m_cv.notify_all();
        if (m_reconciler.joinable()) m_reconciler.join();
    }

private:
    static constexpr auto kTimeout = std::chrono::microseconds(2'000'000);

    static std::string EncodeUint64(std::uint64_t v) {
        std::string s(sizeof(v), '\0');
        memcpy(&s[0], &v, sizeof(v));
        return s;
    }
    static std::uint64_t DecodeUint64(const std::string& s) {
        std::uint64_t v = 0;
        if (s.size() >= sizeof(v)) memcpy(&v, s.data(), sizeof(v));
        return v;
    }
    static std::string MakeVersionKey(int shard) {
        return "hs/v/" + std::to_string(shard);
    }
    static std::string MakeEntryKey(int shard, std::uint64_t version) {
        // Big-endian version so byte-range scans (if added later) are
        // monotonically sorted.
        std::string s = "hs/e/" + std::to_string(shard) + "/";
        char be[8];
        for (int i = 0; i < 8; ++i) be[i] = static_cast<char>((version >> ((7 - i) * 8)) & 0xff);
        s.append(be, 8);
        return s;
    }
    static std::string MakeCursorKey(int node, int shard) {
        return "hs/c/" + std::to_string(node) + "/" + std::to_string(shard);
    }

public: // Also used by the local generation redo format.
    static std::string EncodeEntry(const HeadSyncEntry& e) {
        std::string s(e.EstimateBufferSize(), '\0');
        std::uint8_t* end = e.Write(reinterpret_cast<std::uint8_t*>(&s[0]));
        s.resize(static_cast<size_t>(end - reinterpret_cast<std::uint8_t*>(&s[0])));
        return s;
    }
    static bool DecodeEntry(const std::string& s, HeadSyncEntry& e) {
        constexpr size_t header = 1 + sizeof(SizeType) + sizeof(uint32_t) + 2 * sizeof(int32_t);
        if (s.size() < header || static_cast<unsigned char>(s[0]) > 1) return false;
        uint32_t len;
        memcpy(&len, s.data()+1+sizeof(SizeType), sizeof(len));
        if (len != s.size()-header || ((s[0] == 0) != (len != 0))) return false;
        e.Read(reinterpret_cast<const std::uint8_t*>(s.data()));
        return e.headVID >= 0 && e.m_layer == 0;
    }

private:
    bool ReadCounter(const std::string& key, uint64_t& v) const {
        std::string raw;
        auto ec = m_db->Get(key, &raw, kTimeout, nullptr);
        if (ec == ErrorCode::Key_NotFound) { v = 0; return true; }
        if (ec != ErrorCode::Success || raw.size() != 8) return false;
        v = DecodeUint64(raw);
        return true;
    }

    // Copy-on-write 64-bucket materialized topology overlay. A head VID is
    // immutable: native Add resets an existing VID, it doesn't replace its
    // vector. Keep its first Add (including vector) and final tombstone. This
    // preserves even the mapping for a head added and subsequently deleted.
    // Bucket payloads are paged below the raw-KV value limit.
    static constexpr unsigned kBuckets = 64;
    static constexpr size_t kPage = 128 * 1024;
    struct Bucket { uint64_t version = 0, bytes = 0, checksum = 0; };
    using Image = std::array<Bucket,kBuckets>;
    using Records = std::map<SizeType,std::pair<VersionedEntry,VersionedEntry>>;
    static std::string ImageKey(int shard,uint64_t v) {
        return "hs/s/"+std::to_string(shard)+"/"+std::to_string(v);
    }
    static uint64_t Checksum(const std::string& data) {
        boost::crc_32_type crc;
        crc.process_bytes(data.data(), data.size());
        return (uint64_t(1)<<32) | crc.checksum();
    }
    bool Manifest(int shard,uint64_t v,Image& image,bool strict=false) const {
        std::string raw;
        auto key=ImageKey(shard,v);
        if (m_db->Get(key,&raw,kTimeout,nullptr)!=ErrorCode::Success) return false;
        if (raw.size()==4+sizeof(image)+8 && !raw.compare(0,4,"HSS2")) {
            if (raw.substr(raw.size()-8)!=EncodeUint64(Checksum(key+raw.substr(0,raw.size()-8)))) return false;
            memcpy(image.data(),raw.data()+4,sizeof(image));
        } else if (!strict && raw.size()==4+kBuckets*16 && !raw.compare(0,4,"HSS1")) {
            for(unsigned i=0;i<kBuckets;++i) {
                memcpy(&image[i].version,raw.data()+4+i*16,8);
                memcpy(&image[i].bytes,raw.data()+12+i*16,8);
            }
        } else return false;
        for (auto b:image) if (b.version>v || (!b.version != !b.bytes) ||
                              (strict && b.bytes && !b.checksum)) return false;
        return true;
    }
    bool BucketRecords(int shard,unsigned i,Bucket b,std::vector<VersionedEntry>& out) const {
        if (!b.bytes) return true;
        const auto key=ImageKey(shard,b.version)+"/"+std::to_string(i)+"/";
        std::string data;
        for(uint64_t n=0;data.size()<b.bytes;++n) {
            std::string page;
            if(m_db->Get(key+std::to_string(n),&page,kTimeout,nullptr)!=ErrorCode::Success ||
               page.size()!=std::min<uint64_t>(kPage,b.bytes-data.size())) return false;
            data+=page;
        }
        if (b.checksum && Checksum(data)!=b.checksum) return false;
        size_t pos=0;
        while(pos<data.size()) {
            if(data.size()-pos<16) return false;
            uint64_t ver,len;
            memcpy(&ver,data.data()+pos,8); memcpy(&len,data.data()+pos+8,8); pos+=16;
            VersionedEntry ve{ver,{}};
            if (!ver || ver>b.version || len>data.size()-pos ||
                !DecodeEntry(data.substr(pos,len),ve.entry) || ve.entry.m_shard!=shard ||
                unsigned(ve.entry.headVID)%kBuckets!=i) return false;
            pos+=len;
            out.push_back(std::move(ve));
        }
        return true;
    }
    bool ReadSnapshot(int shard,uint64_t v,std::vector<VersionedEntry>& out,bool strict=false) const {
        Image image{};
        if(!Manifest(shard,v,image,strict)) return false;
        for(unsigned i=0;i<kBuckets;++i)
            if(!BucketRecords(shard,i,image[i],out)) return false;
        std::sort(out.begin(),out.end(),[](const VersionedEntry& a,const VersionedEntry& b){return a.version<b.version;});
        return !out.empty();
    }
    bool PublishSnapshot(int shard,uint64_t base,const std::vector<HeadSyncEntry>& entries) {
        Image image{};
        std::map<unsigned,std::vector<VersionedEntry>> changes;
        if(base) {
            std::string raw;
            auto ec=m_db->Get(ImageKey(shard,base),&raw,kTimeout,nullptr);
            if(ec==ErrorCode::Key_NotFound) {
                // Upgrade: do not certify a legacy prefix unless it can all be read.
                for(uint64_t c=0;c<base;) {
                    auto batch=ReadSince(shard,c,base);
                    if(batch.empty()) return false;
                    c=batch.back().version;
                    for(auto& ve:batch) changes[unsigned(ve.entry.headVID)%kBuckets].push_back(std::move(ve));
                }
            } else if(ec!=ErrorCode::Success || !Manifest(shard,base,image)) return false;
        }
        uint64_t v=base;
        for(const auto& e:entries) changes[unsigned(e.headVID)%kBuckets].push_back({++v,e});
        for(auto& change:changes) {
            unsigned i=change.first;
            std::vector<VersionedEntry> old;
            if(!BucketRecords(shard,i,image[i],old)) return false;
            Records records;
            auto fold=[&](const VersionedEntry& ve) {
                auto& r=records[ve.entry.headVID];
                if(ve.entry.op==HeadSyncEntry::Op::Add) {
                    if(!r.first.version) r.first=ve;
                    r.second.version=0;
                } else r.second=ve;
            };
            for(const auto& ve:old) fold(ve);
            for(const auto& ve:change.second) fold(ve);
            std::string data;
            for(const auto& r:records) for(auto p:{&r.second.first,&r.second.second}) if(p->version) {
                auto encoded=EncodeEntry(p->entry);
                data+=EncodeUint64(p->version)+EncodeUint64(encoded.size())+encoded;
            }
            image[i]={v,data.size(),Checksum(data)};
            const auto key=ImageKey(shard,v)+"/"+std::to_string(i)+"/";
            for(size_t pos=0;pos<data.size();pos+=kPage)
                if(m_db->Put(key+std::to_string(pos/kPage),data.substr(pos,kPage),kTimeout,nullptr)!=ErrorCode::Success)
                    return false;
        }
        std::string manifest="HSS2";
        manifest.append(reinterpret_cast<const char*>(image.data()),sizeof(image));
        manifest+=EncodeUint64(Checksum(ImageKey(shard,v)+manifest));
        return m_db->Put(ImageKey(shard,v),manifest,kTimeout,nullptr)==ErrorCode::Success;
    }

    std::uint64_t LoadLatestVersion(int shard) const {
        std::string out;
        auto ec = m_db->Get(MakeVersionKey(shard), &out, kTimeout, nullptr);
        if (ec != ErrorCode::Success) return 0;
        return DecodeUint64(out);
    }

    static std::mutex& GetShardAppendMutex(int shard) {
        static std::array<std::mutex,64> writers;
        return writers[unsigned(shard)%writers.size()];
    }

    void ReconcileLoop() {
        std::unique_lock<std::mutex> lk(m_cvMutex);
        while (!m_stop) {
            lk.unlock();
            for (int shard : m_shards) {
                ReconcileShard(shard);
            }
            lk.lock();
            m_cv.wait_for(lk, std::chrono::milliseconds(m_reconcileIntervalMs),
                          [this]() { return m_stop; });
        }
    }

    std::shared_ptr<Helper::KeyValueIO> m_db;
    int m_nodeIndex;
    int m_reconcileIntervalMs;

    std::vector<int> m_shards;
    ApplyFn m_apply;
    InstallFn m_install;
    PersistFn m_persist;
    std::mutex m_replayMutex;
    Cursors m_applied, m_acknowledged;

    mutable std::mutex m_cvMutex;
    std::condition_variable m_cv;
    bool m_stop;
    std::thread m_reconciler;
};

} // namespace Distributed
} // namespace SPANN
} // namespace SPTAG

#endif // _SPTAG_SPANN_DISTRIBUTED_HEADSYNCLOG_H_

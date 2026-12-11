// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef _SPTAG_COMMON_TIKV_VERSIONMAP_H_
#define _SPTAG_COMMON_TIKV_VERSIONMAP_H_

#include "IVersionMap.h"
#include "inc/Helper/KeyValueIO.h"
#include <atomic>
#include <string>
#include <vector>
#include <unordered_set>
#include <mutex>
#include <cstring>
#include <chrono>
#include <sstream>
#include <iomanip>
#include <algorithm>

namespace SPTAG
{
    namespace COMMON
    {
        /// TiKVVersionMap stores each VID version as an individual TiKV key.
        ///
        /// Key schema before the TiKVIO namespace prefix is applied:
        ///   vc:{layer}                -> SizeType vector count
        ///   v:{layer}:{vid}           -> uint8_t version for one VID
        ///
        /// Different benchmark runs should use distinct TiKVKeyPrefix values,
        /// or wipe TiKV data before reuse, so old per-VID keys cannot leak into
        /// a new run with the same layer/VID keyspace.
        class TiKVVersionMap : public IVersionMap
        {
        private:
            std::shared_ptr<Helper::KeyValueIO> m_db;
            int m_layer{0};
            std::atomic<SizeType> m_count{0};
            std::atomic<SizeType> m_deleted{0};
            std::atomic<SizeType> m_liveCount{0};
            std::atomic<bool> m_liveCountKnown{false};
            uint8_t m_defaultVersion{0xff};
            std::atomic<SizeType> m_lastPersistedCount{0};
            std::mutex m_metadataMutex;
            bool m_managed{false};
            mutable std::atomic<bool> m_failed{false};

            static constexpr SizeType kMetadataFlushInterval = 65536;

            static constexpr int kWriteStripes = 1024;
            mutable std::mutex m_writeMutex[kWriteStripes];
            std::mutex& VersionMutex(SizeType vid) const { return m_writeMutex[static_cast<size_t>(vid) % kWriteStripes]; }

            static constexpr auto MaxTimeout = std::chrono::microseconds(60000000); // 60s

            std::string CountKey() const
            {
                // A managed view aliases four-byte strings to numeric postings.
                // Keep all version keys in its archived string-key family.
                return (m_managed ? "version/vc:" : "vc:") + std::to_string(m_layer);
            }

            std::string VersionKey(SizeType vid) const
            {
                std::ostringstream key;
                key << (m_managed ? "version/v:" : "v:") << m_layer << ':' << std::setw(10) << std::setfill('0') << vid;
                return key.str();
            }

            uint8_t DefaultVersionForLayer() const
            {
                return m_layer == 0 ? 0xff : 0xfe;
            }

            ErrorCode PutByte(const std::string& key, uint8_t value)
            {
                std::string data(1, static_cast<char>(value));
                return m_db->Put(key, data, MaxTimeout, nullptr);
            }

            ErrorCode PutSizeType(const std::string& key, SizeType value)
            {
                std::string data(reinterpret_cast<const char*>(&value), sizeof(SizeType));
                return m_db->Put(key, data, MaxTimeout, nullptr);
            }

            bool ReadSizeType(const std::string& key, SizeType& value) const
            {
                std::string data;
                auto ret = m_db->Get(key, &data, MaxTimeout, nullptr);
                if (ret == ErrorCode::Success && data.size() == sizeof(SizeType)) {
                    std::memcpy(&value, data.data(), sizeof(SizeType));
                    return true;
                }
                return false;
            }

            bool ReadByte(const std::string& key, uint8_t& value) const
            {
                std::string data;
                auto ret = m_db->Get(key, &data, MaxTimeout, nullptr);
                if (ret == ErrorCode::Success && (!m_managed || data.size() == 1)) {
                    value = data.empty() ? DefaultVersionForLayer() : static_cast<uint8_t>(data[0]);
                    return true;
                }
                if (ret == ErrorCode::Key_NotFound) {
                    value = DefaultVersionForLayer();
                    return true;
                }
                SPTAGLIB_LOG(Helper::LogLevel::LL_Warning,
                    "TiKVVersionMap::ReadByte failed key=%s layer=%d ret=%d; treating as deleted.\n",
                    key.c_str(), m_layer, static_cast<int>(ret));
                value = 0xfe;
                if (m_managed) m_failed = true;
                return false;
            }

            ErrorCode SaveMetadata()
            {
                std::lock_guard<std::mutex> lock(m_metadataMutex);
                if (m_failed) return ErrorCode::Fail;
                auto count = m_count.load();
                auto status = PutSizeType(CountKey(), count);
                if (status == ErrorCode::Success) m_lastPersistedCount = count;
                else if (m_managed) m_failed = true;
                return status;
            }

            void MaybeFlushMetadata()
            {
                SizeType count = m_count.load();
                if (count - m_lastPersistedCount >= kMetadataFlushInterval) {
                    SaveMetadata();
                }
            }

            void EnsureCountAtLeast(SizeType count)
            {
                SizeType current = m_count.load();
                bool updated = false;
                while (current < count) {
                    if (m_count.compare_exchange_weak(current, count)) {
                        updated = true;
                        break;
                    }
                }
                if (updated) {
                    if (!m_managed) MaybeFlushMetadata();
                }
            }

            uint8_t ReadVersionByte(SizeType vid) const
            {
                uint8_t value = 0xfe;
                ReadByte(VersionKey(vid), value);
                return value;
            }

            bool ReadVersionEntry(SizeType vid, uint8_t& value, bool& notExist) const
            {
                std::string data;
                auto ret = m_db->Get(VersionKey(vid), &data, MaxTimeout, nullptr);
                if (ret == ErrorCode::Success && (!m_managed || data.size() == 1)) {
                    notExist = false;
                    value = data.empty() ? DefaultVersionForLayer() : static_cast<uint8_t>(data[0]);
                    return true;
                }
                if (ret == ErrorCode::Key_NotFound) {
                    notExist = true;
                    value = DefaultVersionForLayer();
                    return true;
                }
                SPTAGLIB_LOG(Helper::LogLevel::LL_Warning,
                    "TiKVVersionMap::ReadVersionEntry failed vid=%d layer=%d ret=%d; treating as deleted.\n",
                    vid, m_layer, static_cast<int>(ret));
                notExist = true;
                value = 0xfe;
                if (m_managed) m_failed = true;
                return false;
            }

            bool WriteVersionByte(SizeType vid, uint8_t newVal, uint8_t& oldVal)
            {
                std::lock_guard<std::mutex> lock(VersionMutex(vid));
                if (!ReadByte(VersionKey(vid), oldVal)) {
                    return false;
                }

                auto ret = PutByte(VersionKey(vid), newVal);
                if (ret != ErrorCode::Success) {
                    if (m_managed) m_failed = true;
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                        "TiKVVersionMap::WriteVersionByte failed vid=%d layer=%d ret=%d\n",
                        vid, m_layer, static_cast<int>(ret));
                    return false;
                }
                return true;
            }

            void UpdateDeleteCount(uint8_t oldVal, uint8_t newVal)
            {
                if (oldVal == 0xfe && newVal != 0xfe) {
                    m_deleted.fetch_sub(1, std::memory_order_relaxed);
                    m_liveCount.fetch_add(1, std::memory_order_relaxed);
                } else if (oldVal != 0xfe && newVal == 0xfe) {
                    m_deleted.fetch_add(1, std::memory_order_relaxed);
                    m_liveCount.fetch_sub(1, std::memory_order_relaxed);
                }
            }

        public:
            explicit TiKVVersionMap(bool managed = false) : m_managed(managed) {}
            bool Failed() const { return m_failed.load(); }

            ErrorCode CheckpointManagedCount(SizeType next)
            {
                // Upper layers need not have promoted the latest leaf VID.
                if (next < m_count || (m_layer == 0 && next != m_count))
                    return ErrorCode::Fail;
                m_count = next;
                return ErrorCode::Success;
            }

            void SetDB(std::shared_ptr<Helper::KeyValueIO> db) { m_db = db; }
            void SetLayer(int layer) { m_layer = layer; }
            void SetChunkSize(int) {}

            ErrorCode InitializeRoutingLayer(SizeType size, const std::vector<SizeType>& globalIDs)
            {
                if (m_layer <= 0) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Routing version map requires a non-leaf layer.\n");
                    return ErrorCode::Fail;
                }
                m_count = size;
                m_deleted = size;
                for (SizeType vid : globalIDs) {
                    if (vid < 0 || vid >= size) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Invalid routing VID %lld.\n", (std::int64_t)vid);
                        return ErrorCode::VectorNotFound;
                    }
                    auto ret = PutByte(VersionKey(vid), 0x00);
                    if (ret != ErrorCode::Success) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Cannot initialize routing version for VID %lld: %d.\n",
                            (std::int64_t)vid, static_cast<int>(ret));
                        return ret;
                    }
                    --m_deleted;
                }
                auto ret = PutSizeType(CountKey(), size);
                if (ret != ErrorCode::Success) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Cannot persist routing vector count: %d.\n", static_cast<int>(ret));
                    return ret;
                }
                m_lastPersistedCount = size;
                m_liveCount.store(size - m_deleted.load(std::memory_order_relaxed), std::memory_order_relaxed);
                m_liveCountKnown.store(true, std::memory_order_release);
                return ErrorCode::Success;
            }

            std::shared_ptr<Helper::KeyValueIO> GetDB() const { return m_db; }

            ErrorCode Initialize(SizeType size, SizeType blockSize, SizeType capacity, COMMON::Dataset<SizeType>* globalIDs = nullptr)
            {
                (void)blockSize;
                if (size < 0 || (m_managed && size > capacity)) return ErrorCode::MemoryOverFlow;

                m_count = size;

                if (m_layer > 0 && globalIDs != nullptr && globalIDs->R() > 0) {
                    std::unordered_set<SizeType> aliveIDs;
                    aliveIDs.reserve(static_cast<size_t>(globalIDs->R()));
                    for (SizeType i = 0; i < globalIDs->R(); i++) {
                        SizeType globalID = *(globalIDs->At(i));
                        if (globalID >= 0 && globalID < size) {
                            aliveIDs.insert(globalID);
                        }
                    }

                    m_deleted = size;

                    SizeType written = 0;
                    for (SizeType globalID : aliveIDs) {
                        if (PutByte(VersionKey(globalID), 0x00) == ErrorCode::Success) {
                            written++;
                        } else return ErrorCode::Fail;
                    }
                    m_deleted = size - written;
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                        "TiKVVersionMap::Initialize layer=%d: per-VID mode, size=%d, default=deleted, alive=%d, written=%d, deleted=%d\n",
                        m_layer, size, static_cast<int>(aliveIDs.size()), written, m_deleted.load());
                } else {
                    m_deleted = (m_layer != 0) ? size : 0;
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                        "TiKVVersionMap::Initialize layer=%d: per-VID mode, size=%d, default=%s, deleted=%d\n",
                        m_layer, size, (m_layer != 0) ? "deleted" : "alive", m_deleted.load());
                }
                m_liveCount.store(size - m_deleted.load(std::memory_order_relaxed), std::memory_order_relaxed);
                m_liveCountKnown.store(true, std::memory_order_release);
                return SaveMetadata();
            }

            ErrorCode GetContainedIDs(std::vector<SizeType>& globalIDs) override
            {
                globalIDs.clear();
                const SizeType count = m_count.load();
                if (count <= 0) return ErrorCode::Success;

                constexpr SizeType kBatchSize = 4096;
                ErrorCode result = ErrorCode::Success;
                std::vector<std::string> keys;
                std::vector<std::string> values;
                keys.reserve(kBatchSize);

                for (SizeType batchEnd = 0; batchEnd < count;) {
                    const SizeType batchStart = batchEnd;
                    batchEnd += (std::min)(kBatchSize, count - batchStart);
                    keys.clear();
                    for (SizeType vid = batchStart; vid < batchEnd; vid++) {
                        keys.emplace_back(VersionKey(vid));
                    }

                    values.clear();
                    auto ret = m_db->MultiGet(keys, &values, MaxTimeout, nullptr);
                    if (ret != ErrorCode::Success || (m_managed && values.size() != keys.size())) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Warning,
                            "TiKVVersionMap::GetContainedIDs: MultiGet failed (layer=%d, ret=%d, range=[%d,%d)); treating this range as deleted.\n",
                            m_layer, static_cast<int>(ret), batchStart, batchEnd);
                        result = ErrorCode::Fail;
                        continue;
                    }

                    for (SizeType vid = batchStart; vid < batchEnd; vid++) {
                        size_t index = static_cast<size_t>(vid - batchStart);
                        if (m_managed && values[index].size() > 1) return ErrorCode::Fail;
                        uint8_t version = (index < values.size() && !values[index].empty())
                            ? static_cast<uint8_t>(values[index][0])
                            : DefaultVersionForLayer();
                        if (version != 0xfe) {
                            globalIDs.push_back(vid);
                        }
                    }
                }

                return result;
            }
            
            void DeleteAll() override
            {
                m_deleted = m_count.load();
                m_liveCount.store(0, std::memory_order_relaxed);
                m_liveCountKnown.store(true, std::memory_order_release);
                if (SaveMetadata() != ErrorCode::Success && m_managed) {
                    m_failed = true;
                }
                for (SizeType vid = 0; vid < m_count.load(); vid++) {
                    if (PutByte(VersionKey(vid), 0xfe) != ErrorCode::Success && m_managed) {
                        m_failed = true;
                        return;
                    }
                }
                SaveMetadata();
            }

            bool TryGetLiveCount(SizeType& count) override
            {
                if (m_layer <= 0 || !m_liveCountKnown.load(std::memory_order_acquire)) return false;
                const SizeType live = m_liveCount.load(std::memory_order_relaxed);
                if (live < 0) return false;
                count = live;
                return true;
            }

            void RecordLiveCount(SizeType count) override
            {
                if (m_layer <= 0 || count < 0) return;
                m_liveCount.store(count, std::memory_order_relaxed);
                m_liveCountKnown.store(true, std::memory_order_release);
            }

            SizeType Count() override { return m_count.load(); }
            SizeType GetDeleteCount() override { return 0; }
            std::uint64_t BufferSize() override { return static_cast<std::uint64_t>(m_count.load()) + sizeof(SizeType) * 2 + sizeof(uint8_t); }

            bool Deleted(const SizeType& key) override
            {
                return Deleted(key, VersionReadPolicy::UseCache);
            }

            bool Deleted(const SizeType& key, VersionReadPolicy policy) override
            {
                (void)policy;
                if (m_managed && key >= m_count) return true;
                if (key < 0) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "TiKVVersionMap::Deleted: invalid key %d (max %d)\n", key, m_count.load());
                    return true;
                }
                return ReadVersionByte(key) == 0xfe;
            }

            bool Delete(const SizeType& key) override
            {
                if (key < 0 || (m_managed && key >= m_count)) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "TiKVVersionMap::Delete: invalid key %d (max %d)\n", key, m_count.load());
                    return false;
                }
                uint8_t oldVal;
                if (!WriteVersionByte(key, 0xfe, oldVal)) return false;
                if (oldVal == 0xfe) return false;
                UpdateDeleteCount(oldVal, 0xfe);
                return true;
            }

            uint8_t GetVersion(const SizeType& key) override
            {
                return GetVersion(key, VersionReadPolicy::UseCache);
            }

            uint8_t GetVersion(const SizeType& key, VersionReadPolicy policy) override
            {
                (void)policy;
                if (key < 0 || (m_managed && key >= m_count)) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "TiKVVersionMap::GetVersion: invalid key %d (max %d)\n", key, m_count.load());
                    return 0xfe;
                }
                return ReadVersionByte(key);
            }

            uint8_t& Default() override { return m_defaultVersion; }

            void SetVersion(SizeType& key, uint8_t& version) override
            {
                if (key < 0 || key == MaxSize || m_failed) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "TiKVVersionMap::SetVersion: invalid key %d (max %d)\n", key, m_count.load());
                    return;
                }
                uint8_t oldVal;
                uint8_t storedVersion = version;
                if (!WriteVersionByte(key, storedVersion, oldVal)) return;
                EnsureCountAtLeast(key + 1);
                UpdateDeleteCount(oldVal, storedVersion);
            }

            bool IncVersion(SizeType& key, uint8_t* newVersion, uint8_t expectedOld = 0xff) override
            {
                if (key < 0 || (m_managed && key >= m_count) || m_failed) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "TiKVVersionMap::IncVersion: invalid key %d (max %d)\n", key, m_count.load());
                    return false;
                }

                uint8_t current;
                bool currentNotExist = false;
                if (!ReadVersionEntry(key, current, currentNotExist)) return false;

                constexpr int kMaxCasConflicts = 16;
                for (int attempt = 0; attempt < kMaxCasConflicts; attempt++) {
                    if (current == 0xfe) return false;

                    uint8_t target;
                    if (expectedOld != 0xff) {
                        target = (expectedOld + 1) & 0x7f;
                        if (current == target) {
                            *newVersion = target;
                            return true;
                        }
                        if (current != expectedOld) return false;
                    } else {
                        target = (current + 1) & 0x7f;
                    }

                    std::string newValue(1, static_cast<char>(target));
                    std::string expectedValue = currentNotExist ? std::string() : std::string(1, static_cast<char>(current));
                    bool swapped = false;
                    bool actualNotExist = false;
                    std::string actualValue;
                    auto ret = m_db->CompareAndSwap(VersionKey(key), newValue,
                        currentNotExist, expectedValue, MaxTimeout, nullptr,
                        &swapped, &actualNotExist, &actualValue);
                    if (ret != ErrorCode::Success) {
                        if (m_managed) m_failed = true;
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Warning,
                            "TiKVVersionMap::IncVersion: CAS failed for key %d, ret=%d\n",
                            key, static_cast<int>(ret));
                        return false;
                    }
                    if (swapped) {
                        *newVersion = target;
                        return true;
                    }

                    currentNotExist = actualNotExist;
                    if (m_managed && !actualNotExist && actualValue.size() != 1) {
                        m_failed = true;
                        return false;
                    }
                    current = actualNotExist || actualValue.empty() ? DefaultVersionForLayer() : static_cast<uint8_t>(actualValue[0]);
                }

                SPTAGLIB_LOG(Helper::LogLevel::LL_Warning,
                    "TiKVVersionMap::IncVersion: CAS conflict after %d attempts for key %d\n",
                    kMaxCasConflicts, key);
                return false;
            }

            ErrorCode Save(std::shared_ptr<Helper::DiskIO> output) override
            {
                (void)output;
                return SaveMetadata();
            }

            ErrorCode Save(const std::string& filename) override
            {
                (void)filename;
                return SaveMetadata();
            }

            ErrorCode Load(std::shared_ptr<Helper::DiskIO> input, SizeType blockSize, SizeType capacity) override
            {
                (void)input;
                (void)blockSize;
                return LoadMetadataFromTiKV(capacity);
            }

            ErrorCode Load(const std::string& filename, SizeType blockSize, SizeType capacity) override
            {
                (void)filename;
                (void)blockSize;
                return LoadMetadataFromTiKV(capacity);
            }

            void BatchGetVersions(const std::vector<SizeType>& vids, std::vector<uint8_t>& versions) override
            {
                BatchGetVersions(vids, versions, VersionReadPolicy::UseCache);
            }

            void BatchGetVersions(const std::vector<SizeType>& vids, std::vector<uint8_t>& versions, VersionReadPolicy policy) override
            {
                (void)policy;
                versions.assign(vids.size(), 0xfe);
                if (vids.empty()) return;

                std::vector<size_t> validIndices;
                std::vector<std::string> keys;
                validIndices.reserve(vids.size());
                keys.reserve(vids.size());

                for (size_t i = 0; i < vids.size(); i++) {
                    if (vids[i] >= 0 && (!m_managed || vids[i] < m_count)) {
                        validIndices.push_back(i);
                        keys.push_back(VersionKey(vids[i]));
                    }
                }
                if (keys.empty()) return;

                std::vector<std::string> values;
                auto ret = m_db->MultiGet(keys, &values, MaxTimeout, nullptr);
                if (ret != ErrorCode::Success || (m_managed && values.size() != keys.size())) {
                    if (m_managed) m_failed = true;
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Warning,
                        "TiKVVersionMap::BatchGetVersions: MultiGet failed (layer=%d, ret=%d, keys=%d). Unresolved versions are treated as deleted.\n",
                        m_layer, static_cast<int>(ret), static_cast<int>(keys.size()));
                    return;
                }

                for (size_t i = 0; i < validIndices.size(); i++) {
                    if (m_managed && values[i].size() > 1) {
                        m_failed = true;
                        return;
                    }
                    if (i < values.size() && !values[i].empty()) {
                        versions[validIndices[i]] = static_cast<uint8_t>(values[i][0]);
                    } else {
                        versions[validIndices[i]] = DefaultVersionForLayer();
                    }
                }
            }

            ErrorCode ReadVersionsForMaintenance(const std::vector<SizeType>& vids, std::vector<uint8_t>& versions) override
            {
                if (vids.empty()) {
                    versions.clear();
                    return ErrorCode::Success;
                }
                std::vector<std::string> keys;
                keys.reserve(vids.size());
                for (SizeType vid : vids) keys.push_back(VersionKey(vid));
                std::vector<std::string> values;
                auto ret = m_db->MultiGet(keys, &values, MaxTimeout, nullptr);
                if (ret != ErrorCode::Success || values.size() != vids.size()) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                        "Cannot read complete maintenance versions for layer %d: error %d, expected %zu, received %zu.\n",
                        m_layer, static_cast<int>(ret), vids.size(), values.size());
                    return ret == ErrorCode::Success ? ErrorCode::DiskIOFail : ret;
                }
                versions.resize(vids.size());
                for (size_t i = 0; i < values.size(); ++i) {
                    if (values[i].size() > 1) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Invalid maintenance version for VID %lld.\n",
                            static_cast<long long>(vids[i]));
                        return ErrorCode::DiskIOFail;
                    }
                    versions[i] = values[i].empty() ? DefaultVersionForLayer() : static_cast<uint8_t>(values[i][0]);
                }
                return ErrorCode::Success;
            }

        private:
            ErrorCode LoadMetadataFromTiKV(SizeType capacity)
            {
                SizeType count = 0;
                if (!ReadSizeType(CountKey(), count) || count < 0 || (m_managed && count > capacity)) {
                    if (m_managed) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                            "TiKVVersionMap: missing or invalid count key '%s' (layer=%d).\n",
                            CountKey().c_str(), m_layer);
                        return ErrorCode::Fail;
                    }
                    m_count = 0;
                    m_deleted = 0;
                    m_liveCount.store(0, std::memory_order_relaxed);
                    m_liveCountKnown.store(true, std::memory_order_release);
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Warning,
                        "TiKVVersionMap: failed to read count key '%s' (layer=%d); set count=0.\n",
                        CountKey().c_str(), m_layer);
                    return ErrorCode::Success;
                }
                m_count = count;

                m_deleted = (m_layer != 0) ? m_count.load() : 0;
                m_liveCount.store(0, std::memory_order_relaxed);
                m_liveCountKnown.store(false, std::memory_order_release);
                m_lastPersistedCount = m_count.load();

                SPTAGLIB_LOG(Helper::LogLevel::LL_Info,
                    "TiKVVersionMap: loaded per-VID metadata layer=%d count=%d deleted=%d default=%u\n",
                    m_layer, m_count.load(), m_deleted.load(), static_cast<unsigned>(DefaultVersionForLayer()));
                return ErrorCode::Success;
            }
        };
    }
}

#endif // _SPTAG_COMMON_TIKV_VERSIONMAP_H_

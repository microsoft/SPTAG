// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef _SPTAG_COMMON_IVERSIONMAP_H_
#define _SPTAG_COMMON_IVERSIONMAP_H_

#include "inc/Core/CommonDataStructure.h"
#include "inc/Core/Common/Dataset.h"
#include "inc/Helper/DiskIO.h"
#include <memory>
#include <vector>
#include <string>

namespace SPTAG
{
    namespace COMMON
    {
        enum class VersionReadPolicy
        {
            UseCache,
            BypassCacheNoFill
        };

        /// Abstract interface for version map, allowing both local (in-memory)
        /// and distributed (TiKV-backed) implementations.
        class IVersionMap
        {
        public:
            virtual ~IVersionMap() = default;

            virtual void DeleteAll() = 0;

            virtual SizeType Count() = 0;
            virtual SizeType GetDeleteCount() = 0;
            virtual std::uint64_t BufferSize() = 0;

            virtual bool Deleted(const SizeType& key) = 0;
            virtual bool Deleted(const SizeType& key, VersionReadPolicy policy) { return Deleted(key); }
            virtual bool Delete(const SizeType& key) = 0;

            virtual ErrorCode GetContainedIDs(std::vector<SizeType>& globalIDs) = 0;

            virtual bool TryGetLiveCount(SizeType& count)
            {
                const SizeType total = Count();
                const SizeType deleted = GetDeleteCount();
                if (deleted < 0 || deleted > total) return false;
                count = total - deleted;
                return true;
            }

            virtual void RecordLiveCount(SizeType count)
            {
                (void)count;
            }

            virtual uint8_t GetVersion(const SizeType& key) = 0;
            virtual uint8_t GetVersion(const SizeType& key, VersionReadPolicy policy) { return GetVersion(key); }
            virtual uint8_t& Default() = 0;
            virtual void SetVersion(SizeType& key, uint8_t& version) = 0;
            /// Increment the version of a VID.
            /// @param expectedOld If not 0xff, the caller asserts the current version should be this value.
            ///   LocalVersionMap uses strict compare-and-swap: only the winning caller succeeds.
            ///   If TiKV already holds (expectedOld+1)&0x7f, treat as success (another node did the same increment).
            ///   If TiKV holds a different value, return false (conflict).
            ///   If 0xff, just increment whatever the current value is (no check).
            virtual bool IncVersion(SizeType& key, uint8_t* newVersion, uint8_t expectedOld = 0xff) = 0;

            virtual ErrorCode Save(std::shared_ptr<Helper::DiskIO> output) = 0;
            virtual ErrorCode Save(const std::string& filename) = 0;
            virtual ErrorCode Load(std::shared_ptr<Helper::DiskIO> input, SizeType blockSize, SizeType capacity) = 0;
            virtual ErrorCode Load(const std::string& filename, SizeType blockSize, SizeType capacity) = 0;

            /// Batch version check for a set of VIDs.
            /// Returns a vector of versions (0xfe = deleted) in the same order as vids.
            /// Default implementation does per-VID lookup.
            virtual void BatchGetVersions(const std::vector<SizeType>& vids, std::vector<uint8_t>& versions)
            {
                BatchGetVersions(vids, versions, VersionReadPolicy::UseCache);
            }

            virtual void BatchGetVersions(const std::vector<SizeType>& vids, std::vector<uint8_t>& versions, VersionReadPolicy policy)
            {
                versions.resize(vids.size());
                for (size_t i = 0; i < vids.size(); i++) {
                    if (vids[i] < 0 || vids[i] >= Count()) {
                        versions[i] = 0xfe;
                    } else {
                        versions[i] = GetVersion(vids[i], policy);
                    }
                }
            }

            virtual ErrorCode ReadVersionsForMaintenance(const std::vector<SizeType>& vids, std::vector<uint8_t>& versions)
            {
                BatchGetVersions(vids, versions, VersionReadPolicy::BypassCacheNoFill);
                return ErrorCode::Success;
            }
        };
    }
}

#endif // _SPTAG_COMMON_IVERSIONMAP_H_

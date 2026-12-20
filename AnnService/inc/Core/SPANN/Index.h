// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef _SPTAG_SPANN_INDEX_H_
#define _SPTAG_SPANN_INDEX_H_

#include "inc/Core/Common.h"
#include "inc/Core/VectorIndex.h"

#include "inc/Core/Common/CommonUtils.h"
#include "inc/Core/Common/DistanceUtils.h"
#include "inc/Core/Common/SIMDUtils.h"
#include "inc/Core/Common/QueryResultSet.h"
#include "inc/Core/Common/BKTree.h"
#include "inc/Core/Common/WorkSpacePool.h"
#include "inc/Core/Common/FineGrainedLock.h"
#include "inc/Core/Common/PostingSizeRecord.h"

#include "inc/Core/Common/LabelSet.h"
#include "inc/Helper/KeyValueIO.h"
#include "inc/Helper/SimpleIniReader.h"
#include "inc/Helper/StringConvert.h"
#include "inc/Helper/ThreadPool.h"
#include "inc/Helper/VectorSetReader.h"
#include "inc/Core/Common/IQuantizer.h"

#include "IExtraSearcher.h"
#include "Options.h"
#include "LayerReadLock.h"

#include <functional>
#include <chrono>
#include <shared_mutex>
#include <memory>
#include <condition_variable>
#include <thread>

namespace SPTAG
{

    namespace Helper
    {
        class IniReader;
    }


    namespace SPANN
    {
        template<typename T>
	    class SPANNResultIterator;
        template<typename T>
        class SPANNKnnResultIterator;
        template<typename T>
        class ExtraDynamicSearcher;

        template<typename T>
        class Index;
        template<typename T>
        class Index : public VectorIndex
        {
            friend class SPANNResultIterator<T>;
            friend class SPANNKnnResultIterator<T>;
            friend class ExtraDynamicSearcher<T>;
        private:
            struct LayerSaveGuard : SaveOperationGuard
            {
                Index& index;
                std::unique_lock<std::mutex> coordinator;
                std::unique_lock<LayerMutex> mutations;
                std::unique_ptr<LayerReadLock> mutationContext;
                std::unique_lock<LayerMutex> topology;
                std::unique_ptr<LayerReadLock> topologyContext;
                explicit LayerSaveGuard(Index& owner)
                    : index(owner), coordinator(owner.m_resizeMutex),
                      mutations(owner.m_checkPointLock, std::defer_lock),
                      topology(owner.m_layerMutex, std::defer_lock)
                {
                    index.m_resizingLayers = true;
                }
                ~LayerSaveGuard() override { index.m_resizingLayers = false; }
            };
            ErrorCode AcquireSaveGuard(std::unique_ptr<SaveOperationGuard>& guard) override;
            std::shared_ptr<VectorIndex> m_topIndex;
	        COMMON::Dataset<SizeType> m_topLocalToGlobalID;
            COMMON::ResidentHashMap<SizeType, SizeType> m_topGlobalToLocalID;
            std::mutex m_topHeadAddLock;
            mutable std::shared_timed_mutex m_topLocalToGlobalIDLock;
            std::unordered_map<
                COMMON::ResidentString, COMMON::ResidentString, COMMON::ResidentStringHash,
                std::equal_to<COMMON::ResidentString>,
                COMMON::ResidentAllocator<std::pair<const COMMON::ResidentString, COMMON::ResidentString>>>
                m_topParameters;

            std::shared_ptr<Helper::KeyValueIO> m_db;
            COMMON::ResidentVector<std::shared_ptr<IExtraSearcher>> m_extraSearchers;
            std::shared_ptr<SPTAG::COMMON::IWorkSpaceFactory<ExtraWorkSpace>> m_workSpaceFactory;

            Options m_options;
            mutable LayerMutex m_layerMutex;
            std::atomic_bool m_layerLockEnabled{false};
            std::atomic_bool m_resizingLayers{false};
            std::atomic_bool m_resizeRequested{false};
            std::atomic_bool m_resizeWorkerBusy{false};
            std::atomic<ErrorCode> m_layerResizeStatus{ErrorCode::Success};
            std::mutex m_resizeMutex;
            std::mutex m_resizeRequestMutex;
            std::condition_variable m_resizeRequestCV;
            std::thread m_resizeThread;
            bool m_stopResizeThread = false;
            std::chrono::steady_clock::time_point m_lastLayerResize{};
            std::atomic<SizeType> m_shrinkRejectedRoutingFloor{0};
            std::atomic<std::uint64_t> m_shrinkRejectedTargetWatermark{0};
            std::atomic_int m_shrinkRejectedLayers{0};
            std::atomic_uint64_t m_layerMaintenanceDrainCount{0};

            std::function<float(const T*, const T*, DimensionType)> m_fComputeDistance;
            int m_iBaseSquare;

            std::mutex m_dataAddLock;
            std::atomic<SizeType> m_managedNextID{0};
            std::shared_timed_mutex m_dataDeleteLock;
            LayerMutex m_checkPointLock;

            std::atomic_uint64_t m_addIndexDiagCalls{0};
            std::atomic_uint64_t m_addIndexDiagVectors{0};
            std::atomic_uint64_t m_addIndexLockWaitUs{0};
            std::atomic_uint64_t m_addIndexLockHoldUs{0};
            std::atomic_uint64_t m_addIndexAddCapacityLayer0Us{0};
            std::atomic_uint64_t m_addIndexAddCapacityUpperUs{0};
            std::atomic_uint64_t m_addIndexMetadataUs{0};
            std::atomic_uint64_t m_addIndexLockWaitMaxUs{0};
            std::atomic_uint64_t m_addIndexLockHoldMaxUs{0};

            struct KnnPromotionLogEntry
            {
                std::uint8_t op = 0;
                SizeType vid = -1;
            };

            struct LayerMutationScopeGuard : MutationScopeGuard
            {
                LayerReadLock lock;
                LayerMutationScopeGuard(LayerMutex &mutex, bool enabled) : lock(mutex, enabled) {}
            };

            std::shared_ptr<COMMON::ResidentMemory::Account> m_residentAccount =
                COMMON::ResidentMemory::CurrentAccount();
            std::atomic_bool m_knnMode{false};
            std::atomic_bool m_promotingFromKnn{false};
            std::atomic_bool m_knnPromotionRequested{false};
            std::atomic_uint64_t m_topologyGeneration{0};
            std::atomic_uint64_t m_configGeneration{0};
            mutable std::shared_mutex m_knnMutex;
            COMMON::Dataset<T> m_knnVectors;
            COMMON::Dataset<std::uint8_t> m_knnDeleted;
            std::atomic<SizeType> m_knnCount{0};
            std::atomic<SizeType> m_knnDeletedCount{0};
            std::vector<KnnPromotionLogEntry> m_knnPromotionLog;
            std::atomic_bool m_knnPromotionInvalidated{false};
            std::atomic_bool m_knnStateCorrupted{false};
            std::mutex m_knnWalMutex;
            int m_knnWalFd = -1;
            bool m_knnWalEnabled = false;
            bool m_knnWalBroken = false;
            bool m_knnWalIdentityValid = false;
            std::uint64_t m_knnWalId0 = 0;
            std::uint64_t m_knnWalId1 = 0;
            std::uint64_t m_knnWalId2 = 0;
            std::string m_knnWalPath;
            std::string m_ownedTempStorageDir;
            bool m_buildingFreshKnnCheckpoint = false;
            struct ActiveSaveState
            {
                explicit ActiveSaveState(std::shared_ptr<COMMON::ResidentMemory::Account> account)
                    : stagedIndexDirOwner(account),
                      stagedMetaFileOwner(account),
                      stagedMetaIdxFileOwner(account),
                      stagedQuantFileOwner(account)
                {
                }
                ~ActiveSaveState() noexcept;
                std::string activeSaveDir;
                bool saveRollbackActive = false;
                bool saveLoaderReplaced = false;
                bool saveRelocatingDir = false;
                bool stagedKnnGenAllocated = false;
                bool createdFreshGen0Wal = false;
                std::uint64_t stagedKnnGen = 0;
                int stagedWalFd = -1;
                std::string stagedWalPath;
                bool stagedWalIdentityValid = false;
                std::uint64_t stagedWalId0 = 0;
                std::uint64_t stagedWalId1 = 0;
                std::uint64_t stagedWalId2 = 0;
                bool destHadExistingLoader = false;
                bool destPrevInKnnStage = false;
                std::uint64_t destPrevKnnGen = 0;
                std::string destPrevMetaFile;
                std::string destPrevMetaIdxFile;
                std::string destPrevQuantFile;

                std::uint64_t stagedKnnCheckpointGen = 0;
                COMMON::ResidentStringOwners<1> stagedIndexDirOwner;
                std::string stagedIndexDir;
                COMMON::ResidentStringOwners<1> stagedMetaFileOwner;
                std::string stagedMetaFile;
                COMMON::ResidentStringOwners<1> stagedMetaIdxFileOwner;
                std::string stagedMetaIdxFile;
                COMMON::ResidentStringOwners<1> stagedQuantFileOwner;
                std::string stagedQuantFile;
                bool swappedQuantFile = false;
                bool stateSwappedIn = false;
            };
            std::unique_ptr<ActiveSaveState> m_activeSaveState;

            std::shared_ptr<Helper::Concurrent::ConcurrentQueue<int>> m_freeWorkSpaceIds;
            std::atomic<int> m_workspaceCount = 0;

        public:
            Index()
            {
                m_workSpaceFactory = std::allocate_shared<COMMON::ThreadLocalWorkSpaceFactory<ExtraWorkSpace>>(
                    COMMON::ResidentAllocator<COMMON::ThreadLocalWorkSpaceFactory<ExtraWorkSpace>>());
                //m_workSpaceFactory = std::make_unique<SPTAG::COMMON::SharedPoolWorkSpaceFactory<ExtraWorkSpace>>();
                m_fComputeDistance = std::function<float(const T*, const T*, DimensionType)>(COMMON::DistanceCalcSelector<T>(m_options.m_distCalcMethod));
                m_iBaseSquare = (m_options.m_distCalcMethod != DistCalcMethod::L2) ? COMMON::Utils::GetBase<T>() * COMMON::Utils::GetBase<T>() : 1;
            }

            ~Index();

            ErrorCode SetPostingStore(std::shared_ptr<Helper::KeyValueIO> store) override
            {
                if (m_pQuantizer && !m_pQuantizer->SupportsResidentMemory())
                    return ErrorCode::FailedParseValue;
                if (m_bReady || !m_extraSearchers.empty() || !store || !store->Available() || m_options.m_layers < 1 ||
                    m_options.m_maxID <= 0 ||
                    m_options.m_layers > MaxSize / m_options.m_maxID)
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                                 "Posting storage must be injected before loading/building\n");
                    return ErrorCode::Fail;
                }
                const auto storage = store->GetStorageType();
#ifndef TIKV
                if (storage == Storage::TIKVIO)
                    return ErrorCode::Fail;
#endif
                m_options.m_postingStore = std::move(store);
                m_options.m_storage = storage == Storage::Undefined ? Storage::ROCKSDBIO : storage;
                m_options.m_shareDB = true;
                m_options.m_enableWAL = false;
                m_options.m_recovery = false;
                if (storage != Storage::TIKVIO)
                    m_options.m_distributedVersionMap = false;
                m_options.m_useMultiChunkPosting = false;
                m_options.m_enableDynamicLayers = false;
                m_options.m_enableDynamicLayerShrink = false;
                m_options.Assign(m_options.m_layerStoragePrefixes, std::string());
                m_options.m_update = true;
                m_options.m_asyncMergeInSearch = false;
                m_options.m_asyncAppendQueueSize = 0;
                m_options.m_fDeletePercentageForRefine = 2.0f;
                m_managedNextID = m_options.m_vectorSize;
                m_workSpaceFactory = std::allocate_shared<COMMON::InstanceThreadLocalWorkSpaceFactory<ExtraWorkSpace>>(
                    COMMON::ResidentAllocator<COMMON::InstanceThreadLocalWorkSpaceFactory<ExtraWorkSpace>>());
                if (m_topIndex)
                    return m_topIndex->UseInstanceWorkspaces();
                return ErrorCode::Success;
            }

            std::unique_ptr<MutationScopeGuard> AcquireMutationScope() override
            {
                if (!m_layerLockEnabled.load(std::memory_order_acquire))
                    return nullptr;
                return std::make_unique<LayerMutationScopeGuard>(m_checkPointLock, true);
            }

            std::uint64_t TopologyGeneration() const override
            {
                return m_topologyGeneration.load(std::memory_order_acquire);
            }

            bool IsInKnnStage() const override
            {
                return m_knnMode.load(std::memory_order_acquire);
            }

            ErrorCode DrainUpdates() override
            {
                while (!AllFinished())
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                LayerReadLock topology(m_layerMutex, m_layerLockEnabled);
                if (m_knnMode.load(std::memory_order_acquire))
                    return m_bReady ? ErrorCode::Success : ErrorCode::EmptyIndex;
                if (m_extraSearchers.empty())
                    return ErrorCode::EmptyIndex;
                if (m_options.m_postingStore && m_topIndex)
                {
                    const auto status = m_topIndex->DrainUpdates();
                    if (status != ErrorCode::Success)
                        return status;
                }
                return GetUpdateStatus();
            }

            ErrorCode GetUpdateStatus() const override
            {
                LayerReadLock topology(m_layerMutex, m_layerLockEnabled);
                if (m_knnMode.load(std::memory_order_acquire))
                    return m_bReady ? ErrorCode::Success : ErrorCode::EmptyIndex;
                if (m_extraSearchers.empty())
                    return ErrorCode::EmptyIndex;
                if (m_options.m_postingStore && (!m_topIndex || m_topIndex->GetUpdateStatus() != ErrorCode::Success))
                    return ErrorCode::Fail;
                for (const auto &searcher : m_extraSearchers)
                {
                    if (!searcher)
                        return ErrorCode::EmptyIndex;
                    auto status = searcher->UpdateStatus();
                    if (status != ErrorCode::Success)
                        return status;
                }
                return ErrorCode::Success;
            }

            ErrorCode ReserveVectorIDs(SizeType count, SizeType limit, SizeType &first) override;
            uint64_t ResidentGrowthBytes(SizeType count) const override;
            ErrorCode PrepareResidentGrowth(SizeType count) override;
            ErrorCode PrepareResidentReads() override;
            ErrorCode InsertAt(const void *data, SizeType count, DimensionType dimension, SizeType first) override;

            void SetQuantizerADC(bool p_enableADC) override
            {
                const bool lockMutations = m_layerLockEnabled.load(std::memory_order_acquire) &&
                                           !LayerReadLock::IsHeld(m_checkPointLock);
                const bool lockTopology = m_layerLockEnabled.load(std::memory_order_acquire) &&
                                          !LayerReadLock::IsHeld(m_layerMutex);
                std::unique_lock<LayerMutex> mutations(m_checkPointLock, std::defer_lock);
                std::unique_lock<LayerMutex> topology(m_layerMutex, std::defer_lock);
                if (lockMutations)
                    mutations.lock();
                if (lockTopology)
                    topology.lock();
                m_options.m_enableADC = p_enableADC;
                if (m_pQuantizer)
                    m_pQuantizer->SetEnableADC(p_enableADC);
                if (m_topIndex) {
                    m_topIndex->SetQuantizerADC(p_enableADC);
                }
                m_configGeneration.fetch_add(1, std::memory_order_acq_rel);
            }

            void InitWorkSpace(ExtraWorkSpace* p_exWorkSpace, bool clear = false) const
            {
                // STATIC reads whole postings; dynamic storage addresses individual pages.
                const bool blockIO = m_options.m_storage != Storage::STATIC;
                if (m_options.m_postingStore)
                    p_exWorkSpace->UseWorkerScratch(m_options.m_maxCheck, m_options.m_hashExp);
                const bool reuseBuffers =
                    m_options.m_postingStore && m_options.m_postingStore->CompletesRequestsBeforeReturn();
                if (reuseBuffers)
                    p_exWorkSpace->EnableWorkerBuffers(true);
                if (clear) {
                    p_exWorkSpace->Clear(reuseBuffers ? max(m_options.m_searchInternalResultNum, m_options.m_reassignK)
                                                      : m_options.m_searchInternalResultNum,
                                         (max(m_options.m_postingPageLimit, m_options.m_searchPostingPageLimit) +
                                          m_options.m_bufferLength)
                                             << PageSizeEx,
                                         blockIO, m_options.m_enableDataCompression);
                }
                else {
                    p_exWorkSpace->Initialize(m_options.m_maxCheck, m_options.m_hashExp, max(m_options.m_searchInternalResultNum, m_options.m_reassignK), (max(m_options.m_postingPageLimit, m_options.m_searchPostingPageLimit) + m_options.m_bufferLength) << PageSizeEx, blockIO, m_options.m_enableDataCompression);
                }
                if (reuseBuffers) {
                    return;
                }
                if (!clear || (m_freeWorkSpaceIds &&
                    p_exWorkSpace->m_workspaceOwner.lock() != m_freeWorkSpaceIds)) {
                    if (p_exWorkSpace->m_callback) p_exWorkSpace->m_callback();
                    p_exWorkSpace->m_callback = nullptr;
                    p_exWorkSpace->m_workspaceOwner.reset();
                    p_exWorkSpace->m_workspaceId = -1;
                    int wid = 0;
                    if (m_freeWorkSpaceIds == nullptr || !m_freeWorkSpaceIds->try_pop(wid))
                    {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "FreeWorkSpaceIds is not initalized or the workspace number is not enough! Please increase iothread number.\n");
                        for (auto& req : p_exWorkSpace->m_diskRequests) req.m_status = -1;
                        return;
                    }
                    p_exWorkSpace->m_workspaceOwner = m_freeWorkSpaceIds;
                    p_exWorkSpace->m_workspaceId = wid;
                    p_exWorkSpace->m_callback = [m_freeWorkSpaceIds = m_freeWorkSpaceIds, wid] () {
                        if (m_freeWorkSpaceIds) m_freeWorkSpaceIds->push(wid);
                    };
                }
                if (p_exWorkSpace->m_workspaceId >= 0) {
                    for (auto& req : p_exWorkSpace->m_diskRequests)
                        req.m_status = p_exWorkSpace->m_workspaceId;
                }
            }

            inline std::shared_ptr<VectorIndex> GetMemoryIndex() { LayerReadLock lock(m_layerMutex, m_layerLockEnabled); return m_topIndex; }
            inline std::shared_ptr<IExtraSearcher> GetDiskIndex(int layer = 0) { LayerReadLock lock(m_layerMutex, m_layerLockEnabled); if (layer >= 0 && layer < m_extraSearchers.size()) return m_extraSearchers[layer]; else return nullptr; }
            inline Options* GetOptions() { return &m_options; }

            inline SizeType GetNumSamples() const
            {
                return m_options.m_postingStore ? m_managedNextID.load() : GetNumSamples(0);
            }
            inline SizeType GetNumSamples(int layer) const
            {
                LayerReadLock lock(m_layerMutex, m_layerLockEnabled);
                if (m_knnMode.load(std::memory_order_acquire))
                    return m_knnCount.load(std::memory_order_acquire) -
                           m_knnDeletedCount.load(std::memory_order_acquire);
                if (layer < m_extraSearchers.size()) return m_extraSearchers[layer]->GetNumSamples();
                return m_topIndex ? m_topIndex->GetNumSamples() : 0;
            }
            inline DimensionType GetFeatureDim() const
            {
                LayerReadLock lock(m_layerMutex, m_layerLockEnabled);
                if (m_knnMode.load(std::memory_order_acquire) || !m_topIndex)
                    return m_options.m_dim;
                return m_topIndex->GetFeatureDim();
            }
            inline SizeType GetValueSize() const { return m_options.m_dim * sizeof(T); }

            inline int GetCurrMaxCheck() const { return m_options.m_maxCheck; }
            inline int GetNumThreads() const { return m_options.m_iSSDNumberOfThreads; }
            inline DistCalcMethod GetDistCalcMethod() const { return m_options.m_distCalcMethod; }
            inline IndexAlgoType GetIndexAlgoType() const { return IndexAlgoType::SPANN; }
            inline VectorValueType GetVectorValueType() const { return GetEnumValueType<T>(); }

            void SetQuantizer(std::shared_ptr<SPTAG::COMMON::IQuantizer> quantizer) override;

            std::shared_ptr<SPTAG::COMMON::IQuantizer> GetQuantizer() override
            {
                LayerReadLock lock(m_layerMutex, m_layerLockEnabled);
                return m_pQuantizer;
            }

            std::shared_ptr<const SPTAG::COMMON::IQuantizer> GetQuantizer() const override
            {
                LayerReadLock lock(m_layerMutex, m_layerLockEnabled);
                return m_pQuantizer;
            }

            inline float AccurateDistance(const void* pX, const void* pY) const { 
                if (m_options.m_distCalcMethod == DistCalcMethod::L2) return m_fComputeDistance((const T*)pX, (const T*)pY, m_options.m_dim);

                float xy = m_iBaseSquare - m_fComputeDistance((const T*)pX, (const T*)pY, m_options.m_dim);
                if (m_options.m_distCalcMethod == DistCalcMethod::InnerProduct) return 1.0f - xy;
                
                float xx = m_iBaseSquare - m_fComputeDistance((const T*)pX, (const T*)pX, m_options.m_dim);
                float yy = m_iBaseSquare - m_fComputeDistance((const T*)pY, (const T*)pY, m_options.m_dim);
                return 1.0f - xy / (sqrt(xx) * sqrt(yy));
            }
            inline float ComputeDistance(const void* pX, const void* pY) const { return m_fComputeDistance((const T*)pX, (const T*)pY, m_options.m_dim); }
            inline float GetDistance(const void* target, const SizeType idx) const {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "GetDistance NOT SUPPORT FOR SPANN");
                return -1;
            }
            inline bool ContainSample(const SizeType idx) const { return ContainSample(idx, 0); }
            inline bool ContainSample(const SizeType idx, int layer) const { 
                LayerReadLock lock(m_layerMutex, m_layerLockEnabled);
                if (m_knnMode.load(std::memory_order_acquire))
                {
                    std::shared_lock<std::shared_mutex> knnLock(m_knnMutex);
                    return idx >= 0 && idx < m_knnCount.load(std::memory_order_acquire) && (*m_knnDeleted[idx]) == 0;
                }
                if (layer < m_extraSearchers.size()) return m_extraSearchers[layer]->ContainSample(idx); 
                else {
                    auto it = m_topGlobalToLocalID.find(idx);
                    if (it == m_topGlobalToLocalID.end()) return false;
                    return m_topIndex->ContainSample(it->second);
                }
            }

            std::shared_ptr<std::vector<std::uint64_t>> BufferSize() const
            {
                LayerReadLock lock(m_layerMutex, m_layerLockEnabled);
                std::shared_ptr<std::vector<std::uint64_t>> buffersize(new std::vector<std::uint64_t>);
                if (m_knnMode.load(std::memory_order_acquire))
                {
                    std::shared_lock<std::shared_mutex> knnLock(m_knnMutex);
                    buffersize->push_back(m_knnVectors.BufferSize());
                    buffersize->push_back(m_knnDeleted.BufferSize());
                    return std::move(buffersize);
                }
                auto headIndexBufferSize = m_topIndex->BufferSize();
                buffersize->insert(buffersize->end(), headIndexBufferSize->begin(), headIndexBufferSize->end());
                buffersize->push_back(sizeof(long long) * m_topIndex->GetNumSamples());
                return std::move(buffersize);
            }

            std::shared_ptr<std::vector<std::string>> GetIndexFiles() const
            {
                LayerReadLock lock(m_layerMutex, m_layerLockEnabled);
                std::shared_ptr<std::vector<std::string>> files(new std::vector<std::string>);
                if (m_knnMode.load(std::memory_order_acquire))
                {
                    const std::string prefix =
                        m_options.m_knnCheckpointGen > 0
                            ? (std::string("knn_ckpt_") + std::to_string(m_options.m_knnCheckpointGen) + FolderSep)
                            : std::string();
                    files->push_back(prefix + "knn_vectors.bin");
                    files->push_back(prefix + "knn_deleted.bin");
                    return std::move(files);
                }
                auto headfiles = m_topIndex->GetIndexFiles();
                for (auto file : *headfiles) {
                    files->push_back(m_options.m_headIndexFolder + FolderSep + file);
                }
                files->push_back(m_options.m_headIDFile);
                return std::move(files);
            }

            ErrorCode SaveConfig(std::shared_ptr<Helper::DiskIO> p_configout);
            ErrorCode SaveIndexData(const std::vector<std::shared_ptr<Helper::DiskIO>>& p_indexStreams);

            ErrorCode LoadConfig(Helper::IniReader& p_reader);
            ErrorCode LoadIndexData(const std::vector<std::shared_ptr<Helper::DiskIO>>& p_indexStreams);
            ErrorCode LoadIndexDataFromMemory(const std::vector<ByteArray>& p_indexBlobs);
            ErrorCode PrepareSaveIndexToDir(const std::string& p_folderPath) override;
            void RollbackSaveIndexToDir(const std::string& p_folderPath) override;
            ErrorCode FinalizeSaveIndexToDir(const std::string& p_folderPath) override;
            ErrorCode FinalizeLoadIndex(bool p_fromDirectory, const std::string& p_loaderDir = std::string()) override;

            using VectorIndex::BuildIndex;
            using VectorIndex::AddIndex;
            using VectorIndex::DeleteIndex;
            using VectorIndex::SearchIndex;
            using VectorIndex::SearchIndexWithFilter;

            ErrorCode BuildIndex(const void* p_data, SizeType p_vectorNum, DimensionType p_dimension, bool p_normalized = false, bool p_shareOwnership = false);
            ErrorCode BuildIndex(bool p_normalized = false);
            ErrorCode SearchIndex(QueryResult &p_query, bool p_searchDeleted = false) const;
            ErrorCode SearchIndex(QueryResult &p_query, SearchStats* p_stats, bool p_searchDeleted = false) const;

            std::shared_ptr<ResultIterator> GetIterator(const void* p_target, bool p_searchDeleted = false, std::function<bool(const ByteArray&)> p_filterFunc = nullptr, int p_maxCheck = 0, int p_maxPostingLimit = 0) const;
            ErrorCode SearchIndexIterativeNext(QueryResult& p_results, COMMON::WorkSpace* workSpace, int batch, int& resultCount, bool p_isFirst, bool p_searchDeleted = false) const;
            ErrorCode SearchIndexIterativeEnd(std::unique_ptr<COMMON::WorkSpace> workSpace) const;
            ErrorCode SearchIndexIterativeEnd(std::unique_ptr<SPANN::ExtraWorkSpace> extraWorkspace) const;
            bool SearchIndexIterativeFromNeareast(QueryResult& p_query, COMMON::WorkSpace* p_space, bool p_isFirst, bool p_searchDeleted = false) const;
            std::unique_ptr<COMMON::WorkSpace> RentWorkSpace(int batch, std::function<bool(const ByteArray&)> p_filterFunc = nullptr, int p_maxCheck = 0) const;
            ErrorCode SearchIndexIterative(QueryResult& p_headQuery, QueryResult& p_query, COMMON::WorkSpace* p_indexWorkspace, ExtraWorkSpace* p_extraWorkspace, int p_batch, int& resultCount, bool first) const;

            ErrorCode SearchIndexWithFilter(QueryResult& p_query, std::function<bool(const ByteArray&)> filterFunc, int maxCheck = 0, bool p_searchDeleted = false, int maxPostingLimit = 0) const;

            ErrorCode SearchHeadIndex(QueryResult& p_query, int p_tolayer, ExtraWorkSpace *p_exWorkSpace = nullptr) const;
            ErrorCode SearchDiskIndex(QueryResult& p_query, SearchStats* p_stats = nullptr, int p_tolayer = 0, ExtraWorkSpace *p_exWorkSpace = nullptr) const;
	        ErrorCode SearchDiskIndexIterative(QueryResult& p_headQuery, QueryResult& p_query, ExtraWorkSpace* extraWorkspace) const;
            ErrorCode DebugSearchDiskIndex(QueryResult& p_query, int p_subInternalResultNum, int p_internalResultNum,
                SearchStats* p_stats = nullptr, std::set<SizeType>* truth = nullptr, std::map<SizeType, std::set<SizeType>>* found = nullptr) const;
            ErrorCode UpdateIndex();

            ErrorCode SetParameter(const char* p_param, const char* p_value, const char* p_section = nullptr);
            std::string GetParameter(const char* p_param, const char* p_section = nullptr) const;

            inline const void* GetSample(const SizeType idx) const { return nullptr; }
            inline SizeType GetNumDeleted() const { return GetNumDeleted(0); }
            inline SizeType GetNumDeleted(int layer) const
            {
                LayerReadLock lock(m_layerMutex, m_layerLockEnabled);
                if (m_knnMode.load(std::memory_order_acquire))
                    return 0;
                if (layer < m_extraSearchers.size()) return m_extraSearchers[layer]->GetNumDeleted();
                return m_topIndex ? m_topIndex->GetNumDeleted() : 0;
            }
            inline bool NeedRefine() const
            {
                LayerReadLock lock(m_layerMutex, m_layerLockEnabled);
                if (m_knnMode.load(std::memory_order_acquire) || !m_topIndex) return false;
                // Coordinated checkpoints preserve head slots and mappings; topology rebuilds compact them.
                if (m_layerLockEnabled) return false;
                return m_topIndex->NeedRefine();
                //return GetNumDeleted(0) > (size_t)(GetNumSamples(0) * m_options.m_fDeletePercentageForRefine);
            }
            ErrorCode RefineSearchIndex(QueryResult &p_query, bool p_searchDeleted = false) const { return ErrorCode::Undefined; }
            ErrorCode SearchTree(QueryResult& p_query) const { return ErrorCode::Undefined; }
            ErrorCode AddHeadIndex(const void* p_data, SizeType VID, uint8_t version, DimensionType p_dimension, int tolayer, ExtraWorkSpace* extraWorkspace)
            {
                LayerReadLock lock(m_layerMutex, m_layerLockEnabled);
                if (m_layerLockEnabled && (VID < 0 || VID >= m_options.m_maxID || tolayer < 0 ||
                    (tolayer < m_extraSearchers.size() &&
                     tolayer > ((std::numeric_limits<SizeType>::max)() - VID) / m_options.m_maxID))) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Head VID %lld cannot be represented in layer %d.\n",
                        (std::int64_t)VID, tolayer);
                    return ErrorCode::Key_OverFlow;
                }
                if (tolayer < m_extraSearchers.size()) {
                    std::shared_ptr<VectorSet> vectorSet(new BasicVectorSet(ByteArray((std::uint8_t*)p_data, m_options.m_dim * sizeof(T), false),
                        GetEnumValueType<T>(), m_options.m_dim, 1));
                    return m_extraSearchers[tolayer]->AddIndex(extraWorkspace, vectorSet, VID);
                }

                std::unique_lock<std::mutex> headAdmission(m_topHeadAddLock);
                auto it = m_topGlobalToLocalID.find(VID);
                if (it != m_topGlobalToLocalID.end()) {
                    m_topIndex->ResetIndex(it->second);
                    headAdmission.unlock();
                    RequestLayerResize();
                    return ErrorCode::Success;
                }

                SizeType begin, end;
                ErrorCode ret;
                if ((ret = m_topIndex->AddIndexId(p_data, 1, p_dimension, begin, end)) != ErrorCode::Success)
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failed to add head index for VID %d to top index.\n", VID);
                    return ret;
                }

                {
                    std::unique_lock<std::shared_timed_mutex> tmplock(m_topLocalToGlobalIDLock);
                    ret = m_topLocalToGlobalID.AddBatch(1);
                    if (ret != ErrorCode::Success)
                        return ret;
                    *(m_topLocalToGlobalID.At(begin)) = VID;
                    m_topGlobalToLocalID[VID] = begin;
                }
                headAdmission.unlock();
                ret = m_topIndex->AddIndexIdx(begin, end);
                if (ret == ErrorCode::Success) RequestLayerResize();
                return ret;
            }
            
            ErrorCode GetHeadIndexMapping(int tolayer, std::vector<SizeType>& globalIDs) {
                LayerReadLock lock(m_layerMutex, m_layerLockEnabled);
                globalIDs.clear();
                if (m_knnMode.load(std::memory_order_acquire)) {
                    return ErrorCode::Success;
                }
                if (tolayer >= m_extraSearchers.size()) {
                    for (SizeType i = 0; i < m_topLocalToGlobalID.R(); i++) {
                        if (m_topIndex->ContainSample(i))
                            globalIDs.push_back(*(m_topLocalToGlobalID.At(i)));
                    }
                    return ErrorCode::Success;
                }
                return m_extraSearchers[tolayer]->GetContainedIDs(globalIDs);
            }

            std::string GetPriorityID(SizeType headID, int tolayer)
            {
                return std::to_string(headID);
            }

            ErrorCode AddIndex(const void* p_data, SizeType p_vectorNum, DimensionType p_dimension, std::shared_ptr<MetadataSet> p_metadataSet, bool p_withMetaIndex = false, bool p_normalized = false) 
            { 
                return AddIndex(p_data, p_vectorNum, p_dimension, p_metadataSet, p_withMetaIndex, p_normalized, nullptr); 
            }
            ErrorCode AddIndex(const void* p_data, SizeType p_vectorNum, DimensionType p_dimension, std::shared_ptr<MetadataSet> p_metadataSet, bool p_withMetaIndex, bool p_normalized, SizeType* VID);
            ErrorCode DeleteIndex(const SizeType& p_id) { LayerReadLock gate(m_checkPointLock, m_layerLockEnabled); return DeleteIndex(p_id, 0); }
            ErrorCode ResetIndex(const SizeType& p_id) { LayerReadLock gate(m_checkPointLock, m_layerLockEnabled); return ResetIndex(p_id, 0); }
            ErrorCode DeleteIndex(const SizeType& p_id, int layer);
            ErrorCode ResetIndex(const SizeType& p_id, int layer);

            ErrorCode DeleteIndex(const void* p_vectors, SizeType p_vectorNum);
            ErrorCode RefineIndex(const std::vector<std::shared_ptr<Helper::DiskIO>> &p_indexStreams,
                                  IAbortOperation *p_abort, std::vector<SizeType> *p_mapping);
            ErrorCode RefineIndex(std::shared_ptr<VectorIndex>& p_newIndex) { return ErrorCode::Undefined; }

            ErrorCode Check() override;

            ErrorCode SetWorkSpaceFactory(std::unique_ptr<SPTAG::COMMON::IWorkSpaceFactory<SPTAG::COMMON::IWorkSpace>> up_workSpaceFactory)
            {
                SPTAG::COMMON::IWorkSpaceFactory<SPTAG::COMMON::IWorkSpace>* raw_generic_ptr = up_workSpaceFactory.release();
                if (!raw_generic_ptr) return ErrorCode::Fail;


                SPTAG::COMMON::IWorkSpaceFactory<ExtraWorkSpace>* raw_specialized_ptr = dynamic_cast<SPTAG::COMMON::IWorkSpaceFactory<ExtraWorkSpace>*>(raw_generic_ptr);
                if (!raw_specialized_ptr)
                {
                    // If it is of type SPTAG::COMMON::WorkSpace, we should pass on to child index
                    if (!m_topIndex) 
                    {
                        delete raw_generic_ptr;
                        return ErrorCode::Fail;
                    }
                    else
                    {
                        return m_topIndex->SetWorkSpaceFactory(std::unique_ptr<SPTAG::COMMON::IWorkSpaceFactory<SPTAG::COMMON::IWorkSpace>>(raw_generic_ptr));
                    }
                    
                }
                else
                {
                    m_workSpaceFactory = std::unique_ptr<SPTAG::COMMON::IWorkSpaceFactory<ExtraWorkSpace>>(raw_specialized_ptr);
                    return ErrorCode::Success;
                }
            }

        private:
            ErrorCode ValidateDynamicLayers() const;
            void StartLayerResizeWorker();
            void RequestLayerResize();
            void RequestKnnPromotionIfNeeded();
            ErrorCode EnsureKnnDatasetRowsLocked(SizeType targetRows, SizeType& prevVecR, SizeType& prevDelR);
            void RollbackKnnDatasetRowsLocked(SizeType prevVecR, SizeType prevDelR);
            void ReplaceDuplicateKnnMetaLocked(const std::string& meta, SizeType newVID, SizeType validBound);
            void CloseKnnWalLocked();
            ErrorCode OpenKnnWalLocked();
            ErrorCode AppendKnnWalRecord(std::uint8_t op, SizeType beginVID, SizeType count, const void* payload,
                                         std::uint32_t payloadBytes, std::int64_t* outPreOffset = nullptr);
            bool RollbackKnnWalToOffset(std::int64_t preOffset);
            ErrorCode ReplayKnnWal();
            ErrorCode BuildKnnStage(std::shared_ptr<Helper::VectorSetReader>& p_reader);
            ErrorCode SearchKnnIndex(QueryResult& p_query, SearchStats* p_stats, bool p_searchDeleted,
                                     const std::function<bool(const ByteArray&)>& p_filterFunc = nullptr) const;
            ErrorCode PromoteKnnToSpann();
            bool ShouldAttemptAutomaticShrink() const;
            bool PostingMaintenanceFinished();
            ErrorCode ResizeTopLayer(bool shrink, bool automatic = false);
            ErrorCode DrainLayerMaintenance(const std::chrono::steady_clock::time_point& deadline);
            ErrorCode GrowTopLayerInternal();
            ErrorCode ShrinkTopLayerInternal(bool automatic);
            ErrorCode PublishLayerCandidate(Index<T>& candidate, const std::string& directory, bool& published);
            std::string LayerStoragePrefix(int layer) const;
            bool CheckHeadIndexType();
            void SelectHeadAdjustOptions(int p_vectorCount);
            int SelectHeadDynamicallyInternal(const std::shared_ptr<COMMON::BKTree> p_tree, int p_nodeID, const Options& p_opts, std::vector<int>& p_selected);
            void SelectHeadDynamically(const std::shared_ptr<COMMON::BKTree> p_tree, int p_vectorCount, std::vector<int>& p_selected);

            template <typename InternalDataType>
            bool SelectHeadInternal(std::shared_ptr<Helper::VectorSetReader>& p_reader);

            ErrorCode BuildIndexInternalLayer(std::shared_ptr<Helper::VectorSetReader>& p_reader);

            ErrorCode BuildIndexInternal(std::shared_ptr<Helper::VectorSetReader>& p_reader, std::shared_ptr<Helper::ReaderOptions> &vectorOptions);

        public:
            ErrorCode GrowTopLayer();
            ErrorCode ShrinkTopLayer();
            std::uint64_t GetHeadMemoryUsage() const;
            ErrorCode GetLayerResizeStatus() const { return m_layerResizeStatus.load(); }
            std::uint64_t GetLayerMaintenanceDrainCount() const { return m_layerMaintenanceDrainCount.load(std::memory_order_relaxed); }
            bool AllowSearchMaintenance() const { return !m_resizingLayers.load(); }
            void PrepareDB(std::shared_ptr<Helper::KeyValueIO>& db, int layer = 0);
            
            bool AllFinished() { 
                if (m_resizeRequested || m_knnPromotionRequested || m_resizeWorkerBusy || m_resizingLayers ||
                    m_promotingFromKnn)
                    return false;
                return PostingMaintenanceFinished();
            }

            void GetDBStat() {
                LayerReadLock lock(m_layerMutex, m_layerLockEnabled);
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Current Vector Num: %d, Deleted: %d .\n", GetNumSamples(), GetNumDeleted());
                if (m_options.m_storage != Storage::STATIC) {
                    for (auto& searcher : m_extraSearchers) {
                        if (searcher) searcher->GetDBStats();
                    }
                }
            }

        protected:
            virtual std::shared_ptr<Helper::KeyValueIO> CreateTiKVLayerDB(const std::string& prefix);

        public:
            void ForceCompaction() { 
                LayerReadLock lock(m_layerMutex, m_layerLockEnabled);
                if (m_options.m_storage == Storage::ROCKSDBIO) {
                    for (auto& searcher : m_extraSearchers) {
                        if (searcher) searcher->ForceCompaction(); 
                    }
                }
            }

            void StopMerge() { SetParameter("InPlace", "true", "BuildSSDIndex"); }

            void OpenMerge() { SetParameter("InPlace", "false", "BuildSSDIndex"); }
            
            ErrorCode Checkpoint() {
                if (m_layerLockEnabled) return SaveIndex(m_options.m_indexDirectory);
                /** Lock & wait until all jobs done **/
                while (!AllFinished())
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }

                /** Lock **/
                if (m_options.m_persistentBufferPath == "") return ErrorCode::FailedCreateFile;
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Locking Index\n");
                std::unique_lock<LayerMutex> lock(m_checkPointLock);
                LayerReadLock topology(m_layerMutex, m_layerLockEnabled);

                // Flush block pool states & block mapping states
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Saving storage states\n");
                ErrorCode ret;
                for (auto& searcher : m_extraSearchers) {
                    if (searcher) {
                        if ((ret = searcher->Checkpoint(m_options.m_persistentBufferPath)) != ErrorCode::Success)
                            return ret;
                    }
                }

                /** Flush the checkpoint file: SPTAG states, block pool states, block mapping states **/
                std::string filename = m_options.m_persistentBufferPath + FolderSep + m_options.m_headIndexFolder;
                // Flush SPTAG
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Saving in-memory index to %s\n", filename.c_str());
                if ((ret = m_topIndex->SaveIndex(filename)) != ErrorCode::Success)
                    return ret;
                return ErrorCode::Success;
            }
        };
    } // namespace SPANN
} // namespace SPTAG

#endif // _SPTAG_SPANN_INDEX_H_

// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef _SPTAG_BKT_INDEX_H_
#define _SPTAG_BKT_INDEX_H_

#include "inc/Core/Common.h"
#include "inc/Core/VectorIndex.h"

#include "inc/Core/Common/CommonUtils.h"
#include "inc/Core/Common/DistanceUtils.h"
#include "inc/Core/Common/QueryResultSet.h"
#include "inc/Core/Common/Dataset.h"
#include "inc/Core/Common/WorkSpace.h"
#include "inc/Core/Common/WorkSpacePool.h"
#include "inc/Core/Common/RelativeNeighborhoodGraph.h"
#include "inc/Core/Common/BKTree.h"
#include "inc/Core/Common/LabelSet.h"
#include "inc/Helper/SimpleIniReader.h"
#include "inc/Helper/StringConvert.h"
#include "inc/Helper/ThreadPool.h"
#include "inc/Core/Common/IQuantizer.h"

#include <functional>
#include <shared_mutex>

namespace SPTAG
{

    namespace Helper
    {
        class IniReader;
    }

    namespace BKT
    {
        template<typename T>
        class Index : public VectorIndex
        {
            class RebuildJob : public Helper::ThreadPool::Job {
                COMMON::ResidentMemory::Scope::Context m_memory = COMMON::ResidentMemory::Scope::Capture();

              public:
                RebuildJob(COMMON::Dataset<T> *p_data, COMMON::BKTree *p_tree,
                           COMMON::RelativeNeighborhoodGraph *p_graph, DistCalcMethod p_distMethod, SizeType rows)
                    : m_data(p_data), m_tree(p_tree), m_graph(p_graph), m_distMethod(p_distMethod), m_rows(rows)
                {
                }

                void exec(void* p_workSpace, IAbortOperation* p_abort) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Cannot support job.exec(workspace, abort)!\n");
                }

                void exec(IAbortOperation* p_abort) {
                    COMMON::ResidentMemory::Scope memory(m_memory);
                    std::lock_guard<std::mutex> rebuild(m_tree->RebuildLock());
                    COMMON::BKTree newTrees(*m_tree);
                    std::vector<SizeType> indices(m_rows);
                    std::iota(indices.begin(), indices.end(), 0);
                    newTrees.BuildTrees<T>(*m_data, m_distMethod, 1, &indices, nullptr, false, p_abort);

                    std::unique_lock<std::shared_timed_mutex> lock(*(m_tree->m_lock));
                    const auto *idmap = &(m_tree->GetSampleMap());
                    for (auto iter = idmap->begin(); iter != idmap->end(); iter++) {
                        if (iter->first < 0)
                        {
                            (*m_graph)[-1 - iter->first][m_graph->m_iNeighborhoodSize - 1] = -1;
                        }
                    }
                    m_tree->SwapTree(newTrees);

                    const auto *newidmap = &(m_tree->GetSampleMap());
                    for (auto iter = newidmap->begin(); iter != newidmap->end(); iter++) {
                        if (iter->first < 0)
                        {
                            (*m_graph)[-1 - iter->first][m_graph->m_iNeighborhoodSize - 1] = -2 - iter->second;
                        }
                    }
                }
            private:
                COMMON::Dataset<T>* m_data;
                COMMON::BKTree* m_tree;
                COMMON::RelativeNeighborhoodGraph* m_graph;
                DistCalcMethod m_distMethod;
                SizeType m_rows;
            };

        private:
            // data points
            COMMON::Dataset<T> m_pSamples;
        
            // BKT structures. 
            COMMON::BKTree m_pTrees;

            // Graph structure
            COMMON::RelativeNeighborhoodGraph m_pGraph;

            COMMON::ResidentStringOwners<4> m_fileNames;
            template <typename TField, typename U> void AssignParameter(TField &field, U &&value)
            {
                if constexpr (std::is_same_v<TField, std::string>)
                    m_fileNames.Assign(field, std::string(std::forward<U>(value)));
                else
                    field = std::forward<U>(value);
            }
            std::string m_sBKTFilename;
            std::string m_sGraphFilename;
            std::string m_sDataPointsFilename;
            std::string m_sDeleteDataPointsFilename;

            SizeType m_addCountForRebuild;
            float m_fDeletePercentageForRefine;
            mutable std::mutex m_dataAddLock; // protect data and graph
            std::shared_timed_mutex m_dataDeleteLock;
            COMMON::LabelSet m_deletedID;

            Helper::ThreadPool m_threadPool;
            int m_iNumberOfThreads;

            DistCalcMethod m_iDistCalcMethod;
            std::function<float(const T*, const T*, DimensionType)> m_fComputeDistance;
            int m_iBaseSquare;

            int m_iMaxCheck;        
            int m_iThresholdOfNumberOfContinuousNoBetterPropagation;
            int m_iNumberOfInitialDynamicPivots;
            int m_iNumberOfOtherDynamicPivots;
            int m_iHashTableExp;
            bool m_instanceWorkspaces = false;
            std::shared_ptr<SPTAG::COMMON::IWorkSpaceFactory<SPTAG::COMMON::WorkSpace>> m_workSpaceFactory;

          public:
            Index()
            {
#define DefineBKTParameter(VarName, VarType, DefaultValue, RepresentStr) AssignParameter(VarName, DefaultValue);

#include "inc/Core/BKT/ParameterDefinitionList.h"
#undef DefineBKTParameter

                m_pSamples.SetName("Vector");
                m_fComputeDistance = std::function<float(const T*, const T*, DimensionType)>(COMMON::DistanceCalcSelector<T>(m_iDistCalcMethod));
                m_iBaseSquare = (m_iDistCalcMethod != DistCalcMethod::L2) ? COMMON::Utils::GetBase<T>() * COMMON::Utils::GetBase<T>() : 1;
                m_workSpaceFactory = std::allocate_shared<COMMON::ThreadLocalWorkSpaceFactory<COMMON::WorkSpace>>(
                    COMMON::ResidentAllocator<COMMON::ThreadLocalWorkSpaceFactory<COMMON::WorkSpace>>());
            }

            ~Index() {}

            inline SizeType GetNumSamples() const { return m_pSamples.R(); }
            inline SizeType GetNumDeleted() const { return (SizeType)m_deletedID.Count(); }
            inline DimensionType GetFeatureDim() const { return m_pSamples.C(); }
        
            inline int GetCurrMaxCheck() const { return m_iMaxCheck; }
            inline int GetNumThreads() const { return m_iNumberOfThreads; }
            inline DistCalcMethod GetDistCalcMethod() const { return m_iDistCalcMethod; }
            inline IndexAlgoType GetIndexAlgoType() const { return IndexAlgoType::BKT; }
            inline VectorValueType GetVectorValueType() const { return GetEnumValueType<T>(); }
            void SetQuantizer(std::shared_ptr<SPTAG::COMMON::IQuantizer> quantizer);
            
            inline float AccurateDistance(const void* pX, const void* pY) const { 
                if (m_iDistCalcMethod == DistCalcMethod::L2) return m_fComputeDistance((const T*)pX, (const T*)pY, m_pSamples.C());

                float xy = m_iBaseSquare - m_fComputeDistance((const T*)pX, (const T*)pY, m_pSamples.C());
                if (m_iDistCalcMethod == DistCalcMethod::InnerProduct) return 1.0f - xy;

                float xx = m_iBaseSquare - m_fComputeDistance((const T*)pX, (const T*)pX, m_pSamples.C());
                float yy = m_iBaseSquare - m_fComputeDistance((const T*)pY, (const T*)pY, m_pSamples.C());
                return 1.0f - xy / (sqrt(xx) * sqrt(yy));
            }
            inline float ComputeDistance(const void* pX, const void* pY) const { return m_fComputeDistance((const T*)pX, (const T*)pY, m_pSamples.C()); }
            inline float GetDistance(const void* target, const SizeType idx) const {
                return ComputeDistance(target, m_pSamples.At(idx));
            }
            inline const void* GetSample(const SizeType idx) const { return (void*)m_pSamples[idx]; }
            inline bool ContainSample(const SizeType idx) const { return idx >= 0 && idx < m_deletedID.R() && !m_deletedID.Contains(idx); }
            inline bool NeedRefine() const { return m_deletedID.Count() > (size_t)(GetNumSamples() * m_fDeletePercentageForRefine); }
            std::shared_ptr<std::vector<std::uint64_t>> BufferSize() const
            {
                std::lock_guard<std::mutex> lock(m_dataAddLock);
                std::shared_ptr<std::vector<std::uint64_t>> buffersize(new std::vector<std::uint64_t>);
                buffersize->push_back(m_pSamples.BufferSize());
                buffersize->push_back(m_pTrees.BufferSize());
                buffersize->push_back(m_pGraph.BufferSize());
                buffersize->push_back(m_deletedID.BufferSize());
                return std::move(buffersize);
            }

            std::shared_ptr<std::vector<std::string>> GetIndexFiles() const
            {
                std::shared_ptr<std::vector<std::string>> files(new std::vector<std::string>);
                files->push_back(m_sDataPointsFilename);
                files->push_back(m_sBKTFilename);
                files->push_back(m_sGraphFilename);
                files->push_back(m_sDeleteDataPointsFilename);
                return std::move(files);
            }

            ErrorCode SaveConfig(std::shared_ptr<Helper::DiskIO> p_configout);
            ErrorCode SaveIndexData(const std::vector<std::shared_ptr<Helper::DiskIO>>& p_indexStreams);

            ErrorCode LoadConfig(Helper::IniReader& p_reader);
            ErrorCode LoadIndexData(const std::vector<std::shared_ptr<Helper::DiskIO>>& p_indexStreams);
            ErrorCode LoadIndexDataFromMemory(const std::vector<ByteArray>& p_indexBlobs);

            using VectorIndex::BuildIndex;
            using VectorIndex::AddIndex;
            using VectorIndex::DeleteIndex;
            using VectorIndex::SearchIndex;
            using VectorIndex::SearchIndexWithFilter;

            ErrorCode BuildIndex(const void* p_data, SizeType p_vectorNum, DimensionType p_dimension, bool p_normalized = false, bool p_shareOwnership = false);
            ErrorCode SearchIndex(QueryResult &p_query, bool p_searchDeleted = false) const;

            std::shared_ptr<ResultIterator> GetIterator(const void* p_target, bool p_searchDeleted = false, std::function<bool(const ByteArray&)> p_filterFunc = nullptr, int p_maxCheck = 0, int p_maxPostingLimit = 0) const;
            ErrorCode SearchIndexIterativeNext(QueryResult& p_query, COMMON::WorkSpace* workSpace, int p_batch, int& resultCount, bool p_isFirst, bool p_searchDeleted) const;
            ErrorCode SearchIndexIterativeEnd(std::unique_ptr<COMMON::WorkSpace> workSpace) const;
            bool SearchIndexIterativeFromNeareast(QueryResult& p_query, COMMON::WorkSpace* p_space, bool p_isFirst, bool p_searchDeleted = false) const;
            std::unique_ptr<COMMON::WorkSpace> RentWorkSpace(int batch, std::function<bool(const ByteArray&)> p_filterFunc = nullptr, int p_maxCheck = 0) const;
            ErrorCode SearchIndexWithFilter(QueryResult& p_query, std::function<bool(const ByteArray&)> filterFunc, int maxCheck = 0, bool p_searchDeleted = false, int maxPostingLimit = 0) const;
            ErrorCode RefineSearchIndex(QueryResult &p_query, bool p_searchDeleted = false) const;
            ErrorCode SearchTree(QueryResult &p_query) const;
            ErrorCode AddIndex(const void* p_data, SizeType p_vectorNum, DimensionType p_dimension, std::shared_ptr<MetadataSet> p_metadataSet, bool p_withMetaIndex = false, bool p_normalized = false);
            ErrorCode AddIndexIdx(SizeType begin, SizeType end);
            ErrorCode AddIndexId(const void* p_data, SizeType p_vectorNum, DimensionType p_dimension, SizeType& beginHead, SizeType& endHead);
            ErrorCode DeleteIndex(const void* p_vectors, SizeType p_vectorNum);
            ErrorCode DeleteIndex(const SizeType& p_id);
            ErrorCode ResetIndex(const SizeType& p_id) {
                if (m_deletedID.Reset(p_id)) return ErrorCode::Success;
                return ErrorCode::VectorNotFound;
            }

            ErrorCode SetParameter(const char* p_param, const char* p_value, const char* p_section = nullptr);
            std::string GetParameter(const char* p_param, const char* p_section = nullptr) const;
            ErrorCode UpdateIndex();

            ErrorCode RefineIndex(const std::vector<std::shared_ptr<Helper::DiskIO>> &p_indexStreams,
                                  IAbortOperation *p_abort, std::vector<SizeType> *p_mapping);
            ErrorCode RefineIndex(std::shared_ptr<VectorIndex>& p_newIndex);
            ErrorCode UseInstanceWorkspaces() override
            {
                m_workSpaceFactory = std::allocate_shared<COMMON::WorkerWorkSpaceFactory>(
                    COMMON::ResidentAllocator<COMMON::WorkerWorkSpaceFactory>(), m_iMaxCheck,
                    m_pGraph.m_iMaxCheckForRefineGraph, m_iHashTableExp);
                m_instanceWorkspaces = true;
                return ErrorCode::Success;
            }
            uint64_t ResidentGrowthBytes(SizeType count) const override
            {
                if (count < 0 || static_cast<int64_t>(m_pSamples.R()) + count > m_iDataCapacity)
                    return (std::numeric_limits<uint64_t>::max)();
                const auto target = m_pSamples.R() + count;
                auto result = m_pSamples.ResidentGrowthBytes(target);
                result = COMMON::ResidentAddBytes(result, m_pGraph.ResidentGrowthBytes(target));
                result = COMMON::ResidentAddBytes(result, m_deletedID.ResidentGrowthBytes(target));
                const auto trees = COMMON::ResidentMultiplyBytes(2, m_pTrees.ResidentPeakBytes(target));
                // Every append has end <= target and sizePerTree() >= 0. No append
                // can enqueue a rebuild below this threshold, even during a cascade.
                if (trees == (std::numeric_limits<uint64_t>::max)() || target >= m_addCountForRebuild)
                    return COMMON::ResidentAddBytes(result, trees);
                return result;
            }
            ErrorCode GetUpdateStatus() const override
            {
                return m_threadPool.hasFailed() ? ErrorCode::Fail : ErrorCode::Success;
            }
            ErrorCode DrainUpdates() override
            {
                while (!m_threadPool.allClear())
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                return GetUpdateStatus();
            }
            ErrorCode PrepareResidentGrowth(SizeType count) override
            {
                return ResidentGrowthBytes(count) == (std::numeric_limits<uint64_t>::max)() ? ErrorCode::MemoryOverFlow
                                                                                            : ErrorCode::Success;
            }
            ErrorCode PrepareResidentReads() override
            {
                return ErrorCode::Success;
            }

            ErrorCode SetWorkSpaceFactory(std::unique_ptr<SPTAG::COMMON::IWorkSpaceFactory<SPTAG::COMMON::IWorkSpace>> up_workSpaceFactory)
            {
                SPTAG::COMMON::IWorkSpaceFactory<SPTAG::COMMON::IWorkSpace>* raw_generic_ptr = up_workSpaceFactory.release();
                if (!raw_generic_ptr) return ErrorCode::Fail;


                SPTAG::COMMON::IWorkSpaceFactory<SPTAG::COMMON::WorkSpace>* raw_specialized_ptr = dynamic_cast<SPTAG::COMMON::IWorkSpaceFactory<SPTAG::COMMON::WorkSpace>*>(raw_generic_ptr);
                if (!raw_specialized_ptr)
                {
                    delete raw_generic_ptr;
                    return ErrorCode::Fail;
                }
                else
                {
                    m_workSpaceFactory = std::unique_ptr<SPTAG::COMMON::IWorkSpaceFactory<SPTAG::COMMON::WorkSpace>>(raw_specialized_ptr);
                    return ErrorCode::Success;
                }
            }

            virtual ErrorCode Check() override;

            virtual std::string GetPriorityID(int queryID) const override { return m_pTrees.GetPriorityID(m_pSamples, queryID, m_fComputeDistance); }
        private:

            int SearchIndexIterative(COMMON::QueryResultSet<T>& p_query, COMMON::WorkSpace& p_space, bool p_isFirst, int batch, bool p_searchDeleted, bool p_searchDuplicated) const;

            template <bool(*notDeleted)(const COMMON::LabelSet&, SizeType), bool(*isDup)(COMMON::QueryResultSet<T>&, SizeType, float), bool (*checkFilter)(const std::shared_ptr<MetadataSet> &, SizeType, std::function<bool(const ByteArray &)>)>
            int SearchIterative(COMMON::QueryResultSet<T>& p_query,
                COMMON::WorkSpace& p_space, bool p_isFirst, int batch) const;

            void SearchIndex(COMMON::QueryResultSet<T> &p_query, COMMON::WorkSpace &p_space, bool p_searchDeleted, bool p_searchDuplicated, std::function<bool(const ByteArray&)> filterFunc = nullptr) const;
            template <bool(*notDeleted)(const COMMON::LabelSet&, SizeType), bool(*isDup)(COMMON::QueryResultSet<T>&, SizeType, float), bool(*checkFilter)(const std::shared_ptr<MetadataSet>&, SizeType, std::function<bool(const ByteArray&)>)>
            void Search(COMMON::QueryResultSet<T>& p_query, COMMON::WorkSpace& p_space, std::function<bool(const ByteArray&)> filterFunc) const;
        };
    } // namespace BKT
} // namespace SPTAG

#endif // _SPTAG_BKT_INDEX_H_

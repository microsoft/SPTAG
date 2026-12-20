// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef _SPTAG_SPANN_OPTIONS_H_
#define _SPTAG_SPANN_OPTIONS_H_

#include "inc/Core/Common.h"
#include "inc/Core/Common/ResidentMetadata.h"
#include "inc/Helper/CommonHelper.h"
#include "inc/Helper/KeyValueIO.h"
#include "inc/Helper/StringConvert.h"
#include <algorithm>
#include <string>

namespace SPTAG {
    namespace SPANN {

        constexpr size_t CountOptionStringParameters()
        {
            size_t count = 0;
#define DefineBasicParameter(VarName, VarType, DefaultValue, RepresentStr)                                             \
            if constexpr (std::is_same_v<VarType, std::string>)                                                        \
                ++count;
#define DefineSelectHeadParameter(VarName, VarType, DefaultValue, RepresentStr)                                        \
            if constexpr (std::is_same_v<VarType, std::string>)                                                        \
                ++count;
#define DefineBuildHeadParameter(VarName, VarType, DefaultValue, RepresentStr)                                         \
            if constexpr (std::is_same_v<VarType, std::string>)                                                        \
                ++count;
#define DefineSSDParameter(VarName, VarType, DefaultValue, RepresentStr)                                               \
            if constexpr (std::is_same_v<VarType, std::string>)                                                        \
                ++count;
#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineBasicParameter
#undef DefineSelectHeadParameter
#undef DefineBuildHeadParameter
#undef DefineSSDParameter
            return count;
        }

        class Options
        {
            COMMON::ResidentStringOwners<CountOptionStringParameters()> m_residentStrings;

          public:
            // Public fields remain available for unmanaged configuration staging.
            // Resident Index options are private; internal string writes must
            // use Assign rather than bypassing their ownership admission.
            template <typename T, typename U> void Assign(T &field, U &&value)
            {
                if constexpr (std::is_same_v<T, std::string>)
                    m_residentStrings.Assign(field, std::string(std::forward<U>(value)));
                else
                    field = std::forward<U>(value);
            }
            void SwapResidentString(COMMON::ResidentStringOwners<1> &single, std::string &field,
                                    std::string &singleTarget) noexcept
            {
                m_residentStrings.SwapWithSingle(single, field, singleTarget);
            }
            // Runtime-only injection; never serialized in index configuration.
            std::shared_ptr<Helper::KeyValueIO> m_postingStore;
            VectorValueType m_valueType;
            DistCalcMethod m_distCalcMethod;
            IndexAlgoType m_indexAlgoType;
            DimensionType m_dim;
            std::string m_vectorPath;
            VectorFileType m_vectorType;
            SizeType m_vectorSize; //Optional on condition
            std::string m_vectorDelimiter; //Optional on condition
            std::string m_queryPath;
            VectorFileType m_queryType;
            SizeType m_querySize; //Optional on condition
            std::string m_queryDelimiter; //Optional on condition
            std::string m_warmupPath;
            VectorFileType m_warmupType;
            SizeType m_warmupSize; //Optional on condition
            std::string m_warmupDelimiter; //Optional on condition
            std::string m_truthPath;
            TruthFileType m_truthType;
            bool m_generateTruth;
            std::string m_globalIDPath;
            std::string m_indexDirectory;
            std::string m_headIDFile;
            std::string m_headVectorFile;
            std::string m_headIndexFolder;
            std::string m_deleteIDFile;
            std::string m_ssdIndex;
            bool m_deleteHeadVectors;
            int m_ssdIndexFileNum;
            std::string m_quantizerFilePath;
            SizeType m_datasetRowsInBlock;
            SizeType m_datasetCapacity;

            // Section 2: for selecting head
            bool m_selectHead;
            int m_iTreeNumber;
            int m_iBKTKmeansK;
            int m_iBKTLeafSize;
            int m_iSamples;
            float m_fBalanceFactor;
            int m_iSelectHeadNumberOfThreads;
            bool m_saveBKT;
            // analyze
            bool m_analyzeOnly;
            bool m_calcStd;
            bool m_selectDynamically;
            bool m_noOutput;
            // selection factors
            int m_selectThreshold;
            int m_splitFactor;
            int m_splitThreshold;
            int m_maxRandomTryCount;
            double m_ratio;
            SizeType m_headVectorCount;
            bool m_recursiveCheckSmallCluster;
            bool m_printSizeCount;
            std::string m_selectType;
            bool m_parallelBKTBuild;

            // Section 3: for build head
            bool m_buildHead;

            // Section 4: for build ssd and search ssd
            bool m_enableSSD;
            bool m_buildSsdIndex;
            int m_iSSDNumberOfThreads;
            bool m_enableDeltaEncoding;
            bool m_enablePostingListRearrange;
            bool m_enableDataCompression;
            bool m_enableDictTraining;
            int m_minDictTraingBufferSize;
            int m_dictBufferCapacity;
            int m_zstdCompressLevel;

            // Building
            int m_replicaCount;
            int m_postingPageLimit;
            int m_internalResultNum;
            bool m_outputEmptyReplicaID;
            int m_batches;
            std::string m_tmpdir;
            float m_rngFactor;
            int m_samples;
            bool m_excludehead;
            int m_postingVectorLimit;
            std::string m_fullDeletedIDFile;
            Storage m_storage;
            std::string m_KVFile;
            std::string m_tikvPDAddresses;
            std::string m_tikvKeyPrefix;
            std::string m_ssdMappingFile;
            std::string m_ssdInfoFile;
            std::string m_checksumFile;
            bool m_useDirectIO;
            bool m_enableWAL;
            bool m_disableCheckpoint;

            // Multi-chunk posting (append-only writes for TiKV)
            bool m_useMultiChunkPosting;
            int m_postingCountCacheCapacity;

            // Distributed VersionMap
            bool m_distributedVersionMap;
            bool m_searchCheckVersionMapOnlyLayer0;
            int m_versionChunkSize;
            int m_asyncRpcMaxInflight;

            // GPU building
            int m_gpuSSDNumTrees;
            int m_gpuSSDLeafSize;
            int m_numGPUs;

            // Searching
            std::string m_searchResult;
            std::string m_logFile;
            int m_qpsLimit;
            int m_resultNum;
            int m_truthResultNum;
            int m_queryCountLimit;
            int m_maxCheck;
            int m_hashExp;
            float m_maxDistRatio;
            int m_ioThreads;
            int m_searchPostingPageLimit;
            int m_searchInternalResultNum;
            int m_rerank;
            bool m_recall_analysis;
            int m_debugBuildInternalResultNum;
            bool m_enableADC;
            int m_iotimeout;

            int m_searchThreadNum;

            // Calculating
            std::string m_truthFilePrefix;
            bool m_calTruth;
            bool m_calAllTruth;
            int m_searchTimes;
            int m_minInternalResultNum;
            int m_stepInternalResultNum;
            int m_maxInternalResultNum;
            bool m_onlySearchFinalBatch;

            // Updating
            bool m_disableReassign;
            bool m_searchDuringUpdate;
            int m_reassignK;
            bool m_recovery;

            // Updating(SPFresh Update Test)
            bool m_update;
            bool m_inPlace;
            bool m_outOfPlace;
            float m_latencyLimit;
            int m_step;
            int m_insertThreadNum;
            int m_endVectorNum;
            std::string m_persistentBufferPath;
            int m_appendThreadNum;
            int m_reassignThreadNum;
            int m_batch;
            std::string m_fullVectorPath;

            // Steady State Update
            std::string m_updateFilePrefix;
            std::string m_updateMappingPrefix;
            int m_days;
            int m_deleteQPS;
            int m_sampling;
            bool m_showUpdateProgress;
            int m_mergeThreshold;
            bool m_loadAllVectors;
            bool m_steadyState;
            int m_spdkBatchSize;
            bool m_stressTest;
            int m_bufferLength;
            int m_maxFileSize;
            int m_startFileSize;
            int m_growthFileSize;
            float m_growThreshold;
            float m_fDeletePercentageForRefine;
            bool m_oneClusterCutMax;
            bool m_consistencyCheck;
            bool m_checksumCheck;
            bool m_checksumInRead;
            int m_cacheSize;
            int m_cacheShards;
            bool m_asyncMergeInSearch;
            bool m_centeringToZero;

            // Iterative
            int m_headBatch;
            int m_filterPostingLimit;
            int m_asyncAppendQueueSize;
            bool m_allowZeroReplica;

            // Multi layers
            int m_layers;
            int m_resumeLayer;
            SizeType m_maxID;
            bool m_shareDB;
            bool m_enableDynamicLayers;
            bool m_enableDynamicLayerShrink;
            std::uint64_t m_headMemoryHighWatermark;
            std::uint64_t m_headMemoryTarget;
            std::uint64_t m_headMemoryLowWatermark;
            int m_maxLayers;
            int m_layerResizeTimeoutSeconds;
            int m_layerResizeCooldownSeconds;
            std::string m_layerStoragePrefixes;

            // Adaptive small-dataset KNN stage
            SizeType m_knnThreshold;
            bool m_inKnnStage;
            std::uint64_t m_knnCheckpointGen;

            int GetIOThreadCount() const
            {
                const int threads = (std::max)(m_searchThreadNum, m_iSSDNumberOfThreads);
                if (m_storage == Storage::STATIC) return threads;
                const int layers = m_storage == Storage::FILEIO && m_enableDynamicLayers
                    ? (std::max)(m_layers, m_maxLayers) : m_layers;
                return (std::max)(m_ioThreads, 2 * threads +
                    (layers + 1) * (m_insertThreadNum + m_reassignThreadNum + m_appendThreadNum));
            }

            Options()
            {
#define DefineBasicParameter(VarName, VarType, DefaultValue, RepresentStr) Assign(VarName, DefaultValue);

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineBasicParameter

#define DefineSelectHeadParameter(VarName, VarType, DefaultValue, RepresentStr) Assign(VarName, DefaultValue);

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineSelectHeadParameter

#define DefineBuildHeadParameter(VarName, VarType, DefaultValue, RepresentStr) Assign(VarName, DefaultValue);

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineBuildHeadParameter

#define DefineSSDParameter(VarName, VarType, DefaultValue, RepresentStr) Assign(VarName, DefaultValue);

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineSSDParameter
            }

            // Copies are configuration staging. Assignment into a resident
            // Options retains its destination account and admits each string.
            Options(const Options &other) : m_residentStrings(nullptr)
            {
                *this = other;
            }
            Options &operator=(const Options &other)
            {
                if (this == &other)
                    return *this;
                m_postingStore = other.m_postingStore;
#define DefineBasicParameter(VarName, VarType, DefaultValue, RepresentStr) Assign(VarName, other.VarName);
#define DefineSelectHeadParameter(VarName, VarType, DefaultValue, RepresentStr) Assign(VarName, other.VarName);
#define DefineBuildHeadParameter(VarName, VarType, DefaultValue, RepresentStr) Assign(VarName, other.VarName);
#define DefineSSDParameter(VarName, VarType, DefaultValue, RepresentStr) Assign(VarName, other.VarName);
#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineBasicParameter
#undef DefineSelectHeadParameter
#undef DefineBuildHeadParameter
#undef DefineSSDParameter
                return *this;
            }
            ~Options()
            {
            }

            ErrorCode SetParameter(const char *p_section, const char *p_param, const char *p_value)
            {
                if (nullptr == p_section || nullptr == p_param || nullptr == p_value)
                    return ErrorCode::Fail;

                if (Helper::StrUtils::StrEqualIgnoreCase(p_section, "Base"))
                {
#define DefineBasicParameter(VarName, VarType, DefaultValue, RepresentStr)                                     \
            if (Helper::StrUtils::StrEqualIgnoreCase(p_param, RepresentStr))                                           \
            {                                                                                                          \
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Setting %s with value %s\n", RepresentStr, p_value);          \
                VarType tmp;                                                                                           \
                if (Helper::Convert::ConvertStringTo<VarType>(p_value, tmp))                                           \
                {                                                                                                      \
                    Assign(VarName, std::move(tmp));                                                                   \
                }                                                                                                      \
            }                                                                                                          \
            else

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineBasicParameter

                    ;
                }
                else if (Helper::StrUtils::StrEqualIgnoreCase(p_section, "SelectHead"))
                {
#define DefineSelectHeadParameter(VarName, VarType, DefaultValue, RepresentStr)                                \
            if (Helper::StrUtils::StrEqualIgnoreCase(p_param, RepresentStr))                                           \
            {                                                                                                          \
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Setting %s with value %s\n", RepresentStr, p_value);          \
                VarType tmp;                                                                                           \
                if (Helper::Convert::ConvertStringTo<VarType>(p_value, tmp))                                           \
                {                                                                                                      \
                    Assign(VarName, std::move(tmp));                                                                   \
                }                                                                                                      \
            }                                                                                                          \
            else

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineSelectHeadParameter

                    ;
                }
                else if (Helper::StrUtils::StrEqualIgnoreCase(p_section, "BuildHead"))
                {
#define DefineBuildHeadParameter(VarName, VarType, DefaultValue, RepresentStr)                                 \
            if (Helper::StrUtils::StrEqualIgnoreCase(p_param, RepresentStr))                                           \
            {                                                                                                          \
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Setting %s with value %s\n", RepresentStr, p_value);          \
                VarType tmp;                                                                                           \
                if (Helper::Convert::ConvertStringTo<VarType>(p_value, tmp))                                           \
                {                                                                                                      \
                    Assign(VarName, std::move(tmp));                                                                   \
                }                                                                                                      \
            }                                                                                                          \
            else

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineBuildHeadParameter

                    ;
                }
                else if (Helper::StrUtils::StrEqualIgnoreCase(p_section, "BuildSSDIndex")) {
                    const bool memoryParameter =
                        Helper::StrUtils::StrEqualIgnoreCase(p_param, "HeadMemoryHighWatermark") ||
                        Helper::StrUtils::StrEqualIgnoreCase(p_param, "HeadMemoryLowWatermark") ||
                        Helper::StrUtils::StrEqualIgnoreCase(p_param, "HeadMemoryTarget");
                    const bool resizeParameter = memoryParameter ||
                        Helper::StrUtils::StrEqualIgnoreCase(p_param, "EnableDynamicLayers") ||
                        Helper::StrUtils::StrEqualIgnoreCase(p_param, "EnableDynamicLayerShrink") ||
                        Helper::StrUtils::StrEqualIgnoreCase(p_param, "LayerResizeCooldownSeconds") ||
                        Helper::StrUtils::StrEqualIgnoreCase(p_param, "MaxLayers") ||
                        Helper::StrUtils::StrEqualIgnoreCase(p_param, "LayerResizeTimeoutSeconds");
                    if (memoryParameter && std::strchr(p_value, '-')) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Invalid nonnegative memory parameter %s=%s.\n", p_param, p_value);
                        return ErrorCode::FailedParseValue;
                    }
#define DefineSSDParameter(VarName, VarType, DefaultValue, RepresentStr)                                       \
            if (Helper::StrUtils::StrEqualIgnoreCase(p_param, RepresentStr))                                           \
            {                                                                                                          \
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Setting %s with value %s\n", RepresentStr, p_value);          \
                VarType tmp;                                                                                           \
                if (Helper::Convert::ConvertStringTo<VarType>(p_value, tmp))                                           \
                {                                                                                                      \
                    Assign(VarName, std::move(tmp));                                                                   \
                }                                                                                                      \
                else if (resizeParameter)                                                                              \
                {                                                                                                      \
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Invalid dynamic-layer parameter %s=%s.\n", RepresentStr, p_value); \
                    return ErrorCode::FailedParseValue;                                                                \
                }                                                                                                      \
            }

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineSSDParameter

                    ;
                }
                return ErrorCode::Success;
            }

            std::string GetParameter(const char* p_section, const char* p_param) const
            {
                if (nullptr == p_section || nullptr == p_param) return std::string();

                if (Helper::StrUtils::StrEqualIgnoreCase(p_section, "Base")) {
#define DefineBasicParameter(VarName, VarType, DefaultValue, RepresentStr) \
        if (Helper::StrUtils::StrEqualIgnoreCase(p_param, RepresentStr)) \
        { \
            return SPTAG::Helper::Convert::ConvertToString(VarName); \
        } else \

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineBasicParameter

                    ;
                }
                else if (Helper::StrUtils::StrEqualIgnoreCase(p_section, "SelectHead")) {
#define DefineSelectHeadParameter(VarName, VarType, DefaultValue, RepresentStr) \
        if (Helper::StrUtils::StrEqualIgnoreCase(p_param, RepresentStr)) \
        { \
            return SPTAG::Helper::Convert::ConvertToString(VarName); \
        } else \

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineSelectHeadParameter

                    ;
                }
                else if (Helper::StrUtils::StrEqualIgnoreCase(p_section, "BuildHead")) {
#define DefineBuildHeadParameter(VarName, VarType, DefaultValue, RepresentStr) \
        if (Helper::StrUtils::StrEqualIgnoreCase(p_param, RepresentStr)) \
        { \
            return SPTAG::Helper::Convert::ConvertToString(VarName); \
        } else \

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineBuildHeadParameter

                    ;
                }
                else if (Helper::StrUtils::StrEqualIgnoreCase(p_section, "BuildSSDIndex")) {
#define DefineSSDParameter(VarName, VarType, DefaultValue, RepresentStr) \
        if (Helper::StrUtils::StrEqualIgnoreCase(p_param, RepresentStr)) \
        { \
            return SPTAG::Helper::Convert::ConvertToString(VarName); \
        }

#include "inc/Core/SPANN/ParameterDefinitionList.h"
#undef DefineSSDParameter

                    ;
                }
                return std::string();
            }
        };
    }
}

#endif // _SPTAG_SPANN_OPTIONS_H_
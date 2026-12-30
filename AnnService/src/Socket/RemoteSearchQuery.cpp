// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "inc/Socket/RemoteSearchQuery.h"
#include "inc/Socket/SimpleSerialization.h"

using namespace SPTAG;
using namespace SPTAG::Socket;

RemoteQuery::RemoteQuery() : m_type(QueryType::String)
{
}

std::size_t RemoteQuery::EstimateBufferSize() const
{
    std::size_t sum = 0;
    sum += SimpleSerialization::EstimateBufferSize(MajorVersion());
    sum += SimpleSerialization::EstimateBufferSize(MirrorVersion());
    sum += SimpleSerialization::EstimateBufferSize(m_type);
    sum += SimpleSerialization::EstimateBufferSize(m_queryString);

    return sum;
}

std::uint8_t *RemoteQuery::Write(std::uint8_t *p_buffer) const
{
    p_buffer = SimpleSerialization::SimpleWriteBuffer(MajorVersion(), p_buffer);
    p_buffer = SimpleSerialization::SimpleWriteBuffer(MirrorVersion(), p_buffer);

    p_buffer = SimpleSerialization::SimpleWriteBuffer(m_type, p_buffer);
    p_buffer = SimpleSerialization::SimpleWriteBuffer(m_queryString, p_buffer);

    return p_buffer;
}

const std::uint8_t *RemoteQuery::Read(const std::uint8_t *p_buffer,
                                      const std::uint8_t *p_end,
                                      std::uint32_t p_maxQueryLength)
{
    m_type = QueryType::String;
    m_queryString.clear();

    if (nullptr == p_buffer || nullptr == p_end || p_buffer > p_end)
    {
        return nullptr;
    }

    decltype(MajorVersion()) majorVer = 0;
    decltype(MirrorVersion()) mirrorVer = 0;

    p_buffer = SimpleSerialization::SimpleReadBuffer(p_buffer, p_end, majorVer);
    p_buffer = SimpleSerialization::SimpleReadBuffer(p_buffer, p_end, mirrorVer);
    if (nullptr == p_buffer || majorVer != MajorVersion())
    {
        return nullptr;
    }

    std::uint8_t rawType = 0;
    p_buffer = SimpleSerialization::SimpleReadBuffer(p_buffer, p_end, rawType);
    if (nullptr == p_buffer || rawType != static_cast<std::uint8_t>(QueryType::String))
    {
        return nullptr;
    }
    m_type = static_cast<QueryType>(rawType);

    std::uint32_t queryLen = 0;
    if (nullptr == SimpleSerialization::SimpleReadBuffer(p_buffer, p_end, queryLen) ||
        queryLen > p_maxQueryLength)
    {
        return nullptr;
    }

    p_buffer = SimpleSerialization::SimpleReadBuffer(p_buffer, p_end, m_queryString);
    if (nullptr == p_buffer)
    {
        m_queryString.clear();
        return nullptr;
    }

    return p_buffer;
}

RemoteSearchResult::RemoteSearchResult() : m_status(ResultStatus::Timeout)
{
}

RemoteSearchResult::RemoteSearchResult(const RemoteSearchResult &p_right)
    : m_status(p_right.m_status), m_allIndexResults(p_right.m_allIndexResults)
{
}

RemoteSearchResult::RemoteSearchResult(RemoteSearchResult &&p_right)
    : m_status(std::move(p_right.m_status)), m_allIndexResults(std::move(p_right.m_allIndexResults))
{
}

RemoteSearchResult &RemoteSearchResult::operator=(RemoteSearchResult &&p_right)
{
    m_status = p_right.m_status;
    m_allIndexResults = std::move(p_right.m_allIndexResults);

    return *this;
}

std::size_t RemoteSearchResult::EstimateBufferSize() const
{
    std::size_t sum = 0;
    sum += SimpleSerialization::EstimateBufferSize(MajorVersion());
    sum += SimpleSerialization::EstimateBufferSize(MirrorVersion());

    sum += SimpleSerialization::EstimateBufferSize(m_status);

    sum += sizeof(std::uint32_t);
    for (const auto &indexRes : m_allIndexResults)
    {
        sum += SimpleSerialization::EstimateBufferSize(indexRes.m_indexName);
        sum += sizeof(std::uint32_t);
        sum += sizeof(bool);

        for (const auto &res : indexRes.m_results)
        {
            sum += SimpleSerialization::EstimateBufferSize(res.VID);
            sum += SimpleSerialization::EstimateBufferSize(res.Dist);
        }

        if (indexRes.m_results.WithMeta())
        {
            for (int i = 0; i < indexRes.m_results.GetResultNum(); ++i)
            {
                sum += SimpleSerialization::EstimateBufferSize(indexRes.m_results.GetMetadata(i));
            }
        }
    }

    return sum;
}

std::uint8_t *RemoteSearchResult::Write(std::uint8_t *p_buffer) const
{
    p_buffer = SimpleSerialization::SimpleWriteBuffer(MajorVersion(), p_buffer);
    p_buffer = SimpleSerialization::SimpleWriteBuffer(MirrorVersion(), p_buffer);

    p_buffer = SimpleSerialization::SimpleWriteBuffer(m_status, p_buffer);
    p_buffer = SimpleSerialization::SimpleWriteBuffer(static_cast<std::uint32_t>(m_allIndexResults.size()), p_buffer);
    for (const auto &indexRes : m_allIndexResults)
    {
        p_buffer = SimpleSerialization::SimpleWriteBuffer(indexRes.m_indexName, p_buffer);

        p_buffer = SimpleSerialization::SimpleWriteBuffer(static_cast<std::uint32_t>(indexRes.m_results.GetResultNum()),
                                                          p_buffer);
        p_buffer = SimpleSerialization::SimpleWriteBuffer(indexRes.m_results.WithMeta(), p_buffer);

        for (const auto &res : indexRes.m_results)
        {
            p_buffer = SimpleSerialization::SimpleWriteBuffer(res.VID, p_buffer);
            p_buffer = SimpleSerialization::SimpleWriteBuffer(res.Dist, p_buffer);
        }

        if (indexRes.m_results.WithMeta())
        {
            for (int i = 0; i < indexRes.m_results.GetResultNum(); ++i)
            {
                p_buffer = SimpleSerialization::SimpleWriteBuffer(indexRes.m_results.GetMetadata(i), p_buffer);
            }
        }
    }

    return p_buffer;
}

const std::uint8_t *RemoteSearchResult::Read(const std::uint8_t *p_buffer,
                                             const std::uint8_t *p_end,
                                             std::uint32_t p_maxIndexCount,
                                             std::uint32_t p_maxResultCount)
{
    static_assert(sizeof(bool) == sizeof(std::uint8_t), "Unexpected bool size.");

    auto resetOnError = [this]() -> const std::uint8_t * {
        m_status = ResultStatus::FailedExecute;
        m_allIndexResults.clear();
        return nullptr;
    };

    m_status = ResultStatus::FailedExecute;
    m_allIndexResults.clear();

    if (nullptr == p_buffer || nullptr == p_end || p_buffer > p_end)
    {
        return nullptr;
    }

    decltype(MajorVersion()) majorVer = 0;
    decltype(MirrorVersion()) mirrorVer = 0;

    p_buffer = SimpleSerialization::SimpleReadBuffer(p_buffer, p_end, majorVer);
    p_buffer = SimpleSerialization::SimpleReadBuffer(p_buffer, p_end, mirrorVer);
    if (nullptr == p_buffer || majorVer != MajorVersion())
    {
        return resetOnError();
    }

    std::uint8_t rawStatus = 0;
    p_buffer = SimpleSerialization::SimpleReadBuffer(p_buffer, p_end, rawStatus);
    if (nullptr == p_buffer || rawStatus > static_cast<std::uint8_t>(ResultStatus::Dropped))
    {
        return resetOnError();
    }
    m_status = static_cast<ResultStatus>(rawStatus);

    std::uint32_t len = 0;
    p_buffer = SimpleSerialization::SimpleReadBuffer(p_buffer, p_end, len);
    if (nullptr == p_buffer)
    {
        return resetOnError();
    }

    constexpr std::size_t c_minIndexResultBytes =
        sizeof(std::uint32_t) + sizeof(std::uint32_t) + sizeof(bool);
    if (len > p_maxIndexCount ||
        static_cast<std::size_t>(len) > static_cast<std::size_t>(p_end - p_buffer) / c_minIndexResultBytes)
    {
        return resetOnError();
    }

    m_allIndexResults.resize(len);

    for (auto &indexRes : m_allIndexResults)
    {
        std::uint32_t indexNameLen = 0;
        if (nullptr == SimpleSerialization::SimpleReadBuffer(p_buffer, p_end, indexNameLen) ||
            indexNameLen > c_defaultMaxIndexNameLength)
        {
            return resetOnError();
        }

        p_buffer = SimpleSerialization::SimpleReadBuffer(p_buffer, p_end, indexRes.m_indexName);
        if (nullptr == p_buffer)
        {
            return resetOnError();
        }

        std::uint32_t resNum = 0;
        p_buffer = SimpleSerialization::SimpleReadBuffer(p_buffer, p_end, resNum);
        if (nullptr == p_buffer)
        {
            return resetOnError();
        }

        std::uint8_t rawWithMeta = 0;
        p_buffer = SimpleSerialization::SimpleReadBuffer(p_buffer, p_end, rawWithMeta);
        if (nullptr == p_buffer || rawWithMeta > 1)
        {
            return resetOnError();
        }
        const bool withMeta = (0 != rawWithMeta);

        const std::size_t minPerResultBytes =
            sizeof(SizeType) + sizeof(float) + (withMeta ? sizeof(std::uint32_t) : 0u);
        if (resNum > p_maxResultCount ||
            resNum > static_cast<std::uint32_t>((std::numeric_limits<int>::max)()) ||
            static_cast<std::size_t>(resNum) > static_cast<std::size_t>(p_end - p_buffer) / minPerResultBytes)
        {
            return resetOnError();
        }

        indexRes.m_results.Init(nullptr, static_cast<int>(resNum), withMeta);
        for (auto &res : indexRes.m_results)
        {
            p_buffer = SimpleSerialization::SimpleReadBuffer(p_buffer, p_end, res.VID);
            p_buffer = SimpleSerialization::SimpleReadBuffer(p_buffer, p_end, res.Dist);
            if (nullptr == p_buffer)
            {
                return resetOnError();
            }
        }

        if (withMeta)
        {
            for (int i = 0; i < indexRes.m_results.GetResultNum(); ++i)
            {
                std::uint32_t metaLen = 0;
                if (nullptr == SimpleSerialization::SimpleReadBuffer(p_buffer, p_end, metaLen) ||
                    metaLen > c_defaultMaxMetadataLength)
                {
                    return resetOnError();
                }

                ByteArray meta;
                p_buffer = SimpleSerialization::SimpleReadBuffer(p_buffer, p_end, meta);
                if (nullptr == p_buffer)
                {
                    return resetOnError();
                }
                indexRes.m_results.SetMetadata(i, std::move(meta));
            }
        }
    }

    return p_buffer;
}

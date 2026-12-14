#include "inc/Core/ResultIterator.h"

struct UniqueHandler
{
    std::unique_ptr<SPTAG::COMMON::WorkSpace> m_handler;
};

ResultIterator::ResultIterator(const void *p_index, const void *p_target, bool p_searchDeleted, int p_workspaceBatch, std::function<bool(const ByteArray&)> p_filterFunc, int p_maxCheck)
    : m_index((const VectorIndex *)p_index), m_target(p_target), m_searchDeleted(p_searchDeleted)
{
    m_workspace = new UniqueHandler;
    ((UniqueHandler *)m_workspace)->m_handler = std::move(m_index->RentWorkSpace(p_workspaceBatch, p_filterFunc, p_maxCheck));
    m_isFirstResult = true;
}

ResultIterator::~ResultIterator()
{
    Close();
}

void *ResultIterator::GetWorkSpace()
{
    if (m_workspace == nullptr)
        return nullptr;
    return (((UniqueHandler *)m_workspace)->m_handler).get();
}

std::shared_ptr<QueryResult> ResultIterator::Next(int batch)
{
    if (batch <= 0)
    {
        return std::make_shared<QueryResult>(m_target, 0, m_withMeta, m_withVec);
    }
    if (m_queryResult == nullptr || batch > m_queryResultCapacity ||
        m_queryResult->WithMeta() != m_withMeta || m_queryResult->WithVec() != m_withVec)
    {
        m_queryResult = std::make_unique<QueryResult>(m_target, batch, m_withMeta, m_withVec);
        m_queryResultCapacity = batch;
    }
    else
    {
        m_queryResult->SetResultNum(batch);
    }

    m_queryResult->Reset();
    if (m_workspace == nullptr)
    {
        m_queryResult->SetResultNum(0);
        return m_queryResult;
    }

    int resultCount = 0;
    m_index->SearchIndexIterativeNext(*m_queryResult, (((UniqueHandler *)m_workspace)->m_handler).get(), batch,
                                      resultCount, m_isFirstResult, m_searchDeleted);
    m_isFirstResult = false;
    for (int i = 0; i < resultCount; i++)
    {
        m_queryResult->GetResult(i)->RelaxedMono = (((UniqueHandler *)m_workspace)->m_handler)->m_relaxedMono;
    }
    m_queryResult->SetResultNum(resultCount);
    return m_queryResult;
}

bool ResultIterator::GetRelaxedMono()
{
    if (m_workspace == nullptr)
        return false;

    return (((UniqueHandler *)m_workspace)->m_handler)->m_relaxedMono;
}

SPTAG::ErrorCode ResultIterator::GetErrorCode()
{
    return SPTAG::ErrorCode::Success;
}

    // Add end into destructor.
void ResultIterator::Close()
{
    if (m_workspace != nullptr)
    {
        m_index->SearchIndexIterativeEnd(std::move(((UniqueHandler *)m_workspace)->m_handler));
        delete (UniqueHandler *)m_workspace;
        m_workspace = nullptr;
    }
}

const void *ResultIterator::GetTarget()
{
    return m_target;
}
// namespace SPTAG

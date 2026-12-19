// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef _SPTAG_SPANN_RESULT_ITERATOR_H
#define _SPTAG_SPANN_RESULT_ITERATOR_H

#include<memory>

#include "inc/Core/SPANN/Index.h"
#include "inc/Core/SearchQuery.h"
#include "inc/Core/ResultIterator.h"
#include "inc/Core/Common/WorkSpace.h"
#include "inc/Core/SPANN/IExtraSearcher.h"

namespace SPTAG
{
	namespace SPANN
	{
		template<typename T>
		class SPANNResultIterator : public ResultIterator
		{
		public:
			SPANNResultIterator(const Index<T>* p_spannIndex, const VectorIndex* p_index, const void* p_target,
				std::unique_ptr<SPANN::ExtraWorkSpace> p_extraWorkspace,
				int p_batch, int p_maxCheck,
                std::shared_lock<LayerMutex> p_topologyLock = {}): ResultIterator(p_index, p_target, false, p_batch, nullptr, p_maxCheck),
				m_spannIndex(p_spannIndex),
                m_topologyLock(std::move(p_topologyLock)),
                m_extraWorkspace(std::move(p_extraWorkspace)), 
				m_errorCode(ErrorCode::Success)
		    {
			    m_headQueryResult = std::make_unique<QueryResult>(p_target, p_batch, false);
		    }

			~SPANNResultIterator()
			{
				Close();
			}

			virtual std::shared_ptr<QueryResult> Next(int batch)
			{
                LayerReadLock context(m_spannIndex->m_layerMutex, m_topologyLock.owns_lock(), true);
				if (batch <= 0) {
					return std::make_shared<QueryResult>(m_target, 0, m_withMeta, m_withVec);
				}
				if (m_queryResult == nullptr || batch > m_queryResultCapacity ||
					m_queryResult->WithMeta() != m_withMeta || m_queryResult->WithVec() != m_withVec) {
					m_queryResult = std::make_unique<QueryResult>(m_target, batch, m_withMeta, m_withVec);
					m_queryResultCapacity = batch;
				}
				else {
					m_queryResult->SetResultNum(batch);
				}

			     m_queryResult->Reset();
				 if (m_workspace == nullptr || m_extraWorkspace == nullptr) {
					 m_queryResult->SetResultNum(0);
					 return m_queryResult;
				 }

				 int resultCount = 0;
			     m_errorCode = m_spannIndex->SearchIndexIterative(*m_headQueryResult, *m_queryResult,
					 (COMMON::WorkSpace*)GetWorkSpace(), m_extraWorkspace.get(), batch, resultCount, m_isFirstResult);
			     m_isFirstResult = false;

				 for (int i = 0; i < resultCount; i++)
				 {
					 m_queryResult->GetResult(i)->RelaxedMono = m_extraWorkspace->m_relaxedMono;
				 }
				 m_queryResult->SetResultNum(resultCount);
			     return m_queryResult;	
			}

			virtual bool GetRelaxedMono() 
			{
				if (m_extraWorkspace == nullptr) return false;

				return m_extraWorkspace->m_relaxedMono;
			}

			virtual ErrorCode GetErrorCode()
			{
                return m_errorCode;
			}

			void SetDistanceUpperBound(float p_upperBound) override
			{
				if (m_extraWorkspace != nullptr)
				{
					m_extraWorkspace->m_distanceUpperBound = p_upperBound;
				}
			}

			virtual void Close()
			{
                LayerReadLock context(m_spannIndex->m_layerMutex, m_topologyLock.owns_lock(), true);
				ResultIterator::Close();
			   if (m_extraWorkspace != nullptr) {
				   m_spannIndex->SearchIndexIterativeEnd(std::move(m_extraWorkspace));
				   m_extraWorkspace = nullptr;
			   }
               if (m_topologyLock.owns_lock()) m_topologyLock.unlock();
			}

		private:
			const Index<T>* m_spannIndex;
            std::shared_lock<LayerMutex> m_topologyLock;
			std::unique_ptr<QueryResult> m_headQueryResult;
			std::unique_ptr<SPANN::ExtraWorkSpace> m_extraWorkspace;
            ErrorCode m_errorCode;
		};

		template<typename T>
		class SPANNKnnResultIterator : public ResultIterator
		{
		public:
			SPANNKnnResultIterator(const Index<T>* p_spannIndex, const void* p_target, bool p_searchDeleted,
				std::vector<BasicResult> p_sortedMatches, int p_scanned,
				std::shared_lock<LayerMutex> p_topologyLock = {})
				: ResultIterator(p_target, p_searchDeleted),
				  m_spannIndex(p_spannIndex),
				  m_topologyLock(std::move(p_topologyLock)),
				  m_matches(std::move(p_sortedMatches)),
				  m_scanned(p_scanned)
			{
			}

			~SPANNKnnResultIterator() override
			{
				Close();
			}

			std::shared_ptr<QueryResult> Next(int batch) override
			{
				LayerReadLock context(m_spannIndex->m_layerMutex, m_topologyLock.owns_lock(), true);
				if (batch <= 0)
				{
					return std::make_shared<QueryResult>(m_target, 0, m_withMeta, m_withVec);
				}
				if (m_queryResult == nullptr || batch > m_queryResultCapacity ||
					m_queryResult->WithMeta() != m_withMeta || m_queryResult->WithVec() != m_withVec)
				{
					m_queryResult = std::make_shared<QueryResult>(m_target, batch, m_withMeta, m_withVec);
					m_queryResultCapacity = batch;
				}
				else
				{
					m_queryResult->SetResultNum(batch);
				}
				m_queryResult->Reset();

				int resultCount = 0;
				const size_t vecBytes = static_cast<size_t>(m_spannIndex->GetValueSize());
				while (resultCount < batch && m_cursor < m_matches.size())
				{
					const BasicResult& match = m_matches[m_cursor];
					if (match.Dist >= m_distanceUpperBound)
					{
						m_cursor = m_matches.size();
						break;
					}
					++m_cursor;
					BasicResult* dst = m_queryResult->GetResult(resultCount);
					dst->VID = match.VID;
					dst->Dist = match.Dist;
					dst->RelaxedMono = true;
					if (m_withVec && m_spannIndex->m_knnMode.load(std::memory_order_acquire))
					{
						std::shared_lock<std::shared_mutex> knnLock(m_spannIndex->m_knnMutex);
						if (match.VID >= 0 && match.VID < m_spannIndex->m_knnCount.load(std::memory_order_acquire))
						{
							ByteArray vec = ByteArray::Alloc(vecBytes);
							std::memcpy(vec.Data(), m_spannIndex->m_knnVectors[match.VID], vecBytes);
							m_queryResult->SetVec(resultCount, std::move(vec));
						}
					}
					if (m_withMeta && m_spannIndex->m_pMetadata != nullptr)
					{
						m_queryResult->SetMetadata(resultCount, m_spannIndex->m_pMetadata->GetMetadataCopy(match.VID));
					}
					++resultCount;
				}
				m_isFirstResult = false;
				m_queryResult->SetScanned(m_scanned);
				m_queryResult->SetResultNum(resultCount);
				return m_queryResult;
			}

			bool GetRelaxedMono() override
			{
				return true;
			}

			ErrorCode GetErrorCode() override
			{
				return ErrorCode::Success;
			}

			void SetDistanceUpperBound(float p_upperBound) override
			{
				m_distanceUpperBound = p_upperBound;
			}

			void Close() override
			{
				ResultIterator::Close();
				m_matches.clear();
				if (m_topologyLock.owns_lock())
					m_topologyLock.unlock();
			}

		private:
			const Index<T>* m_spannIndex;
			std::shared_lock<LayerMutex> m_topologyLock;
			std::vector<BasicResult> m_matches;
			std::size_t m_cursor = 0;
			int m_scanned = 0;
			float m_distanceUpperBound = MaxDist;
		};
	}// namespace SPANN
} // namespace SPTAG
#endif

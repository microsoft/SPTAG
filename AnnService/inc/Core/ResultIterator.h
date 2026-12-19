// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef _SPTAG_RESULT_ITERATOR_H
#define _SPTAG_RESULT_ITERATOR_H

#include<memory>

#include "VectorIndex.h"
#include "SearchQuery.h"

typedef SPTAG::VectorIndex VectorIndex;
typedef SPTAG::ByteArray ByteArray;
typedef SPTAG::QueryResult QueryResult;

class ResultIterator
{
public:
	ResultIterator(const void* p_index, const void* p_target, bool p_searchDeleted, int p_workspaceBatch, std::function<bool(const ByteArray&)> p_filterFunc, int p_maxCheck);

	virtual ~ResultIterator();
	
	void* GetWorkSpace();

	virtual std::shared_ptr<QueryResult> Next(int batch);
	
	virtual bool GetRelaxedMono();
	
	virtual SPTAG::ErrorCode GetErrorCode();

	virtual void Close();

	const void* GetTarget();

	void SetWithMeta(bool p_withMeta) { m_withMeta = p_withMeta; }

	void SetWithVec(bool p_withVec) { m_withVec = p_withVec; }

#ifndef SWIG
	virtual void SetDistanceUpperBound(float p_upperBound) { (void)p_upperBound; }

	void HoldTarget(ByteArray p_targetBuffer) { m_byte_target = std::move(p_targetBuffer); }
#endif

protected:
	ResultIterator(const void* p_target, bool p_searchDeleted)
		: m_index(nullptr), m_target(p_target), m_workspace(nullptr), m_searchDeleted(p_searchDeleted), m_isFirstResult(true)
	{
	}

	const VectorIndex* m_index;
	const void* m_target;
	ByteArray m_byte_target;
	std::shared_ptr<QueryResult> m_queryResult;
	int m_queryResultCapacity = 0;
	void* m_workspace;
	bool m_searchDeleted;
	bool m_isFirstResult;
	bool m_withMeta = true;
	bool m_withVec = false;
	int m_batch = 1;
};

#endif
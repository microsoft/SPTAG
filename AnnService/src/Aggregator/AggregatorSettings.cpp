// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "inc/Aggregator/AggregatorSettings.h"

using namespace SPTAG;
using namespace SPTAG::Aggregator;

AggregatorSettings::AggregatorSettings()
    : m_listenAddr("127.0.0.1"),
      m_listenPort("8100"),
      m_allowUnauthenticated(false),
      m_maxPacketBodySize(Socket::Packet::c_defaultMaxBodySize),
      m_maxQueryLength(Socket::RemoteQuery::c_defaultMaxQueryLength),
      m_maxIndexCount(Socket::RemoteSearchResult::c_defaultMaxIndexCount),
      m_maxResultCount(Socket::RemoteSearchResult::c_defaultMaxResultCount),
      m_searchTimeout(100),
      m_threadNum(8),
      m_socketThreadNum(8),
      m_valueType(VectorValueType::Float),
      m_topK(-1),
      m_distMethod(DistCalcMethod::L2)
{
}

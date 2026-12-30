// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "inc/Server/ServiceSettings.h"

using namespace SPTAG;
using namespace SPTAG::Service;

ServiceSettings::ServiceSettings()
    : m_vectorSeparator("|"),
      m_listenAddr("127.0.0.1"),
      m_listenPort("8000"),
      m_allowUnauthenticated(false),
      m_maxPacketBodySize(Socket::Packet::c_defaultMaxBodySize),
      m_maxQueryLength(Socket::RemoteQuery::c_defaultMaxQueryLength),
      m_defaultMaxResultNumber(10),
      m_maxResultNumber(static_cast<SizeType>(Socket::RemoteSearchResult::c_defaultMaxResultCount)),
      m_threadNum(12),
      m_socketThreadNum(8)
{
}

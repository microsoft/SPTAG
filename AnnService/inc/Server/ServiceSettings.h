// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef _SPTAG_SERVER_SERVICESTTINGS_H_
#define _SPTAG_SERVER_SERVICESTTINGS_H_

#include "../Core/Common.h"
#include "../Socket/Packet.h"
#include "../Socket/RemoteSearchQuery.h"

#include <string>

namespace SPTAG
{
namespace Service
{

struct ServiceSettings
{
    ServiceSettings();

    std::string m_vectorSeparator;

    std::string m_listenAddr;

    std::string m_listenPort;

    std::string m_authToken;

    bool m_allowUnauthenticated;

    std::uint32_t m_maxPacketBodySize;

    std::uint32_t m_maxQueryLength;

    SizeType m_defaultMaxResultNumber;

    SizeType m_maxResultNumber;

    SizeType m_threadNum;

    SizeType m_socketThreadNum;
};




} // namespace Server
} // namespace AnnService


#endif // _SPTAG_SERVER_SERVICESTTINGS_H_


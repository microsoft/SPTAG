// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "inc/Aggregator/AggregatorContext.h"
#include "inc/Helper/SimpleIniReader.h"

#include <fstream>

using namespace SPTAG;
using namespace SPTAG::Aggregator;

RemoteMachine::RemoteMachine()
    : m_connectionID(Socket::c_invalidConnectionID), m_status(RemoteMachineStatus::Disconnected)
{
}

AggregatorContext::AggregatorContext(const std::string &p_filePath) : m_initialized(false)
{
    Helper::IniReader iniReader;
    if (ErrorCode::Success != iniReader.LoadIniFile(p_filePath))
    {
        return;
    }

    m_settings.reset(new AggregatorSettings);

    const std::string emptyStr;
    m_settings->m_listenAddr = iniReader.GetParameter("Service", "ListenAddr", std::string("127.0.0.1"));
    m_settings->m_listenPort = iniReader.GetParameter("Service", "ListenPort", std::string("8100"));
    m_settings->m_threadNum = iniReader.GetParameter("Service", "ThreadNumber", static_cast<std::uint32_t>(8));
    m_settings->m_socketThreadNum =
        iniReader.GetParameter("Service", "SocketThreadNumber", static_cast<std::uint32_t>(8));
    m_settings->m_searchTimeout =
        iniReader.GetParameter("Service", "SearchTimeout", static_cast<std::uint32_t>(100));
    m_settings->m_authToken = iniReader.GetParameter("Service", "AuthToken", emptyStr);
    m_settings->m_backendAuthToken = iniReader.GetParameter("Service", "BackendAuthToken", m_settings->m_authToken);
    m_settings->m_allowUnauthenticated = iniReader.GetParameter("Service", "AllowUnauthenticated", false);
    m_settings->m_maxPacketBodySize =
        iniReader.GetParameter("Service", "MaxPacketBodySize", Socket::Packet::c_defaultMaxBodySize);
    if (0 == m_settings->m_maxPacketBodySize || m_settings->m_maxPacketBodySize > Socket::Packet::c_maxBodyCapacity)
    {
        m_settings->m_maxPacketBodySize = Socket::Packet::c_defaultMaxBodySize;
    }
    m_settings->m_maxQueryLength =
        iniReader.GetParameter("Service", "MaxQueryLength", Socket::RemoteQuery::c_defaultMaxQueryLength);
    if (0 == m_settings->m_maxQueryLength)
    {
        m_settings->m_maxQueryLength = Socket::RemoteQuery::c_defaultMaxQueryLength;
    }
    m_settings->m_maxIndexCount =
        iniReader.GetParameter("Service", "MaxIndexCount", Socket::RemoteSearchResult::c_defaultMaxIndexCount);
    if (0 == m_settings->m_maxIndexCount)
    {
        m_settings->m_maxIndexCount = Socket::RemoteSearchResult::c_defaultMaxIndexCount;
    }
    m_settings->m_maxResultCount =
        iniReader.GetParameter("Service", "MaxResultNumber", Socket::RemoteSearchResult::c_defaultMaxResultCount);
    if (0 == m_settings->m_maxResultCount)
    {
        m_settings->m_maxResultCount = Socket::RemoteSearchResult::c_defaultMaxResultCount;
    }

    m_settings->m_centers = iniReader.GetParameter("Service", "Centers", std::string("centers"));
    m_settings->m_valueType = iniReader.GetParameter("Service", "ValueType", VectorValueType::Float);
    m_settings->m_topK = iniReader.GetParameter("Service", "TopK", static_cast<SizeType>(-1));
    m_settings->m_distMethod = iniReader.GetParameter("Service", "DistCalcMethod", DistCalcMethod::L2);

    if (!m_settings->m_allowUnauthenticated && m_settings->m_authToken.empty())
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                     "Authentication token is required for Aggregator. Configure AuthToken in [Service] or set "
                     "AllowUnauthenticated=true only on a trusted isolated loopback interface.\n");
        return;
    }

    SizeType serverNum = iniReader.GetParameter("Servers", "Number", static_cast<SizeType>(0));

    for (SizeType i = 0; i < serverNum; ++i)
    {
        std::string sectionName("Server_");
        sectionName += std::to_string(i);
        if (!iniReader.DoesSectionExist(sectionName))
        {
            continue;
        }

        std::shared_ptr<RemoteMachine> remoteMachine(new RemoteMachine);

        remoteMachine->m_address = iniReader.GetParameter(sectionName, "Address", emptyStr);
        remoteMachine->m_port = iniReader.GetParameter(sectionName, "Port", emptyStr);
        remoteMachine->m_authToken = iniReader.GetParameter(sectionName, "AuthToken", m_settings->m_backendAuthToken);

        if (remoteMachine->m_address.empty() || remoteMachine->m_port.empty())
        {
            continue;
        }

        if (!m_settings->m_allowUnauthenticated && remoteMachine->m_authToken.empty())
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                         "Backend authentication token is required for [%s]. Configure AuthToken / BackendAuthToken.\n",
                         sectionName.c_str());
            return;
        }

        m_remoteServers.push_back(std::move(remoteMachine));
    }

    if (m_settings->m_topK > 0)
    {
        std::ifstream inputStream(m_settings->m_centers, std::ifstream::binary);
        if (!inputStream.is_open())
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failed to read file %s.\n", m_settings->m_centers.c_str());
            return;
        }

        SizeType row = 0;
        DimensionType col = 0;
        inputStream.read((char *)&row, sizeof(SizeType));
        inputStream.read((char *)&col, sizeof(DimensionType));
        if (!inputStream || row <= 0 || col <= 0)
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Invalid center file header in %s.\n",
                         m_settings->m_centers.c_str());
            return;
        }
        if (row > serverNum)
            row = serverNum;
        std::uint64_t totalRecordVectorBytes = ((std::uint64_t)GetValueTypeSize(m_settings->m_valueType)) * row * col;
        ByteArray vectorSet = ByteArray::Alloc(totalRecordVectorBytes);
        char *vecBuf = reinterpret_cast<char *>(vectorSet.Data());
        inputStream.read(vecBuf, totalRecordVectorBytes);
        if (static_cast<std::uint64_t>(inputStream.gcount()) != totalRecordVectorBytes)
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Truncated center file %s.\n", m_settings->m_centers.c_str());
            return;
        }
        inputStream.close();

        m_centers.reset(new BasicVectorSet(vectorSet, m_settings->m_valueType, col, row));
    }
    m_initialized = true;
}

AggregatorContext::~AggregatorContext()
{
}

bool AggregatorContext::IsInitialized() const
{
    return m_initialized;
}

const std::vector<std::shared_ptr<RemoteMachine>> &AggregatorContext::GetRemoteServers() const
{
    return m_remoteServers;
}

const std::shared_ptr<AggregatorSettings> &AggregatorContext::GetSettings() const
{
    return m_settings;
}

const std::shared_ptr<VectorSet> &AggregatorContext::GetCenters() const
{
    return m_centers;
}
// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "inc/Aggregator/AggregatorService.h"
#include "inc/Core/Common/DistanceUtils.h"
#include "inc/Helper/Base64Encode.h"
#include "inc/Server/QueryParser.h"

#include <algorithm>

using namespace SPTAG;
using namespace SPTAG::Aggregator;

AggregatorService::AggregatorService()
    : m_initalized(false), m_shutdownSignals(m_ioContext), m_pendingConnectServersTimer(m_ioContext)
{
}

AggregatorService::~AggregatorService()
{
}

bool AggregatorService::Initialize(const std::string &p_configFilePath)
{
    m_aggregatorContext.reset(new AggregatorContext(p_configFilePath));

    m_initalized = m_aggregatorContext->IsInitialized();

    return m_initalized;
}

void AggregatorService::Run()
{
    if (!m_initalized)
    {
        return;
    }

    auto threadNum = max((SPTAG::SizeType)1, GetContext()->GetSettings()->m_threadNum);
    m_threadPool.reset(new boost::asio::thread_pool(threadNum));

    StartClient();
    StartListen();
    WaitForShutdown();
}

void AggregatorService::Stop()
{
    boost::system::error_code ec;
    m_shutdownSignals.cancel(ec);
    m_pendingConnectServersTimer.cancel(ec);
    m_ioContext.stop();
}

std::uint16_t AggregatorService::GetListenPort() const
{
    return (nullptr != m_socketServer) ? m_socketServer->GetListenPort() : 0;
}

void AggregatorService::StartClient()
{
    auto context = GetContext();
    const auto &settings = context->GetSettings();
    Socket::PacketHandlerMapPtr handlerMap(new Socket::PacketHandlerMap);
    handlerMap->emplace(
        Socket::PacketType::SearchResponse, [this](Socket::ConnectionID p_srcID, Socket::Packet p_packet) {
            boost::asio::post(*m_threadPool,
                              std::bind(&AggregatorService::SearchResponseHanlder, this, p_srcID, std::move(p_packet)));
        });

    m_socketClient.reset(new Socket::Client(handlerMap, settings->m_socketThreadNum, 30, settings->m_backendAuthToken,
                                            settings->m_maxPacketBodySize));

    m_socketClient->SetEventOnConnectionClose([this](Socket::ConnectionID p_cid) {
        auto context = this->GetContext();
        for (const auto &server : context->GetRemoteServers())
        {
            if (nullptr != server && p_cid == server->m_connectionID)
            {
                server->m_status = RemoteMachineStatus::Disconnected;
                this->AddToPendingServers(server);
            }
        }
    });

    {
        std::lock_guard<std::mutex> guard(m_pendingConnectServersMutex);
        m_pendingConnectServers = context->GetRemoteServers();
    }

    ConnectToPendingServers();
}

void AggregatorService::StartListen()
{
    auto context = GetContext();
    const auto &settings = context->GetSettings();
    Socket::PacketHandlerMapPtr handlerMap(new Socket::PacketHandlerMap);
    handlerMap->emplace(
        Socket::PacketType::SearchRequest, [this](Socket::ConnectionID p_srcID, Socket::Packet p_packet) {
            boost::asio::post(*m_threadPool,
                              std::bind(&AggregatorService::SearchRequestHanlder, this, p_srcID, std::move(p_packet)));
        });

    m_socketServer.reset(new Socket::Server(settings->m_listenAddr, settings->m_listenPort, handlerMap,
                                            settings->m_socketThreadNum, settings->m_authToken,
                                            settings->m_allowUnauthenticated, settings->m_maxPacketBodySize));

    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Start to listen %s:%s ...\n", settings->m_listenAddr.c_str(),
                 settings->m_listenPort.c_str());
}

void AggregatorService::WaitForShutdown()
{
    m_ioContext.restart();
    m_shutdownSignals.add(SIGINT);
    m_shutdownSignals.add(SIGTERM);
#ifdef SIGQUIT
    m_shutdownSignals.add(SIGQUIT);
#endif

    m_shutdownSignals.async_wait([this](boost::system::error_code p_ec, int p_signal) {
        if (boost::asio::error::operation_aborted != p_ec)
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Received shutdown signals.\n");
        }
        boost::system::error_code timerEc;
        m_pendingConnectServersTimer.cancel(timerEc);
    });

    m_ioContext.run();
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Start shutdown procedure.\n");

    m_socketServer.reset();
    m_socketClient.reset();
    m_threadPool->stop();
    m_threadPool->join();
}

void AggregatorService::ConnectToPendingServers()
{
    auto context = GetContext();
    std::vector<std::shared_ptr<RemoteMachine>> pendingList;
    pendingList.reserve(context->GetRemoteServers().size());

    {
        std::lock_guard<std::mutex> guard(m_pendingConnectServersMutex);
        pendingList.swap(m_pendingConnectServers);
    }

    for (auto &pendingServer : pendingList)
    {
        if (pendingServer->m_status != RemoteMachineStatus::Disconnected)
        {
            continue;
        }

        pendingServer->m_status = RemoteMachineStatus::Connecting;
        std::shared_ptr<RemoteMachine> server = pendingServer;
        auto runner = [server, this]() {
            if (nullptr == m_socketClient)
            {
                return;
            }
            ErrorCode errCode;
            auto cid = m_socketClient->ConnectToServer(server->m_address, server->m_port, errCode, server->m_authToken);
            if (Socket::c_invalidConnectionID == cid)
            {
                server->m_status = RemoteMachineStatus::Disconnected;
                if (ErrorCode::Socket_FailedResolveEndPoint == errCode)
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[Error] Failed to resolve %s %s.\n",
                                 server->m_address.c_str(), server->m_port.c_str());
                }
                else if (ErrorCode::Socket_AuthenticationFailed == errCode)
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "[Error] Failed to authenticate with backend %s:%s.\n",
                                 server->m_address.c_str(), server->m_port.c_str());
                }
                else
                {
                    this->AddToPendingServers(std::move(server));
                }
            }
            else
            {
                server->m_connectionID = cid;
                server->m_status = RemoteMachineStatus::Connected;
            }
        };
        boost::asio::post(*m_threadPool, std::move(runner));
    }

    m_pendingConnectServersTimer.expires_from_now(boost::posix_time::seconds(30));
    m_pendingConnectServersTimer.async_wait([this](const boost::system::error_code &p_ec) {
        if (boost::asio::error::operation_aborted != p_ec)
        {
            ConnectToPendingServers();
        }
    });
}

void AggregatorService::AddToPendingServers(std::shared_ptr<RemoteMachine> p_remoteServer)
{
    std::lock_guard<std::mutex> guard(m_pendingConnectServersMutex);
    m_pendingConnectServers.emplace_back(std::move(p_remoteServer));
}

void AggregatorService::SearchRequestHanlder(Socket::ConnectionID p_localConnectionID, Socket::Packet p_packet)
{
    auto context = GetContext();
    const auto &settings = context->GetSettings();

    if (0 == p_packet.Header().m_bodyLength ||
        p_packet.Header().m_bodyLength > settings->m_maxPacketBodySize ||
        nullptr == p_packet.Body() || nullptr == p_packet.BodyEnd())
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Invalid aggregator search request body length: %u!\n",
                     p_packet.Header().m_bodyLength);
        if (nullptr != m_socketServer)
        {
            m_socketServer->CloseConnection(p_localConnectionID);
        }
        return;
    }

    Socket::RemoteQuery remoteQuery;
    if (remoteQuery.Read(p_packet.Body(), p_packet.BodyEnd(), settings->m_maxQueryLength) != p_packet.BodyEnd())
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failed to deserialize aggregator search request!\n");
        if (nullptr != m_socketServer)
        {
            m_socketServer->CloseConnection(p_localConnectionID);
        }
        return;
    }

    Socket::PacketHeader requestHeader = p_packet.Header();
    if (Socket::c_invalidConnectionID == requestHeader.m_connectionID)
    {
        requestHeader.m_connectionID = p_localConnectionID;
    }

    std::vector<Socket::ConnectionID> remoteServers;
    remoteServers.reserve(context->GetRemoteServers().size());

    if (settings->m_topK > 0 && nullptr != context->GetCenters() &&
        context->GetRemoteServers().size() == static_cast<std::size_t>(context->GetCenters()->Count()))
    {
        Service::QueryParser queryParser;
        if (ErrorCode::Success != queryParser.Parse(remoteQuery.m_queryString, "|"))
        {
            Socket::Packet failResp;
            failResp.Header().m_packetType = Socket::PacketType::SearchResponse;
            failResp.Header().m_processStatus = Socket::PacketProcessStatus::Failed;
            failResp.Header().m_resourceID = requestHeader.m_resourceID;
            if (failResp.AllocateBuffer(0))
            {
                failResp.Header().WriteBuffer(failResp.HeaderBuffer());
                if (nullptr != m_socketServer)
                {
                    m_socketServer->SendPacket(requestHeader.m_connectionID, std::move(failResp), nullptr);
                }
            }
            return;
        }

        ByteArray vector;
        size_t vectorSize = 0;
        SizeType vectorDimension = 0;
        std::vector<BasicResult> servers;
        switch (settings->m_valueType)
        {
#define DefineVectorValueType(Name, Type)                                                                              \
    case VectorValueType::Name:                                                                                        \
        if (!queryParser.GetVectorElements().empty())                                                                  \
        {                                                                                                              \
            Service::ConvertVectorFromString<Type>(queryParser.GetVectorElements(), vector, vectorDimension);          \
        }                                                                                                              \
        else if (queryParser.GetVectorBase64() != nullptr && queryParser.GetVectorBase64Length() != 0)                 \
        {                                                                                                              \
            vector = ByteArray::Alloc(Helper::Base64::CapacityForDecode(queryParser.GetVectorBase64Length()));         \
            if (Helper::Base64::Decode(queryParser.GetVectorBase64(), queryParser.GetVectorBase64Length(),             \
                                       vector.Data(), vectorSize) &&                                                   \
                vectorSize % GetValueTypeSize(settings->m_valueType) == 0)                                             \
            {                                                                                                          \
                vectorDimension = (SizeType)(vectorSize / GetValueTypeSize(settings->m_valueType));                    \
            }                                                                                                          \
            else                                                                                                       \
            {                                                                                                          \
                vector.Clear();                                                                                        \
            }                                                                                                          \
        }                                                                                                              \
        if (nullptr != vector.Data() && vectorDimension == context->GetCenters()->Dimension())                         \
        {                                                                                                              \
            for (int i = 0; i < context->GetCenters()->Count(); i++)                                                   \
            {                                                                                                          \
                servers.push_back(BasicResult(i, COMMON::DistanceUtils::ComputeDistance(                               \
                                                     (Type *)vector.Data(), (Type *)context->GetCenters()->GetVector(i),\
                                                     vectorDimension, settings->m_distMethod)));                       \
            }                                                                                                          \
        }                                                                                                              \
        break;

#include "inc/Core/DefinitionList.h"
#undef DefineVectorValueType

        default:
            break;
        }

        if (servers.empty())
        {
            Socket::Packet failResp;
            failResp.Header().m_packetType = Socket::PacketType::SearchResponse;
            failResp.Header().m_processStatus = Socket::PacketProcessStatus::Failed;
            failResp.Header().m_resourceID = requestHeader.m_resourceID;
            if (failResp.AllocateBuffer(0))
            {
                failResp.Header().WriteBuffer(failResp.HeaderBuffer());
                if (nullptr != m_socketServer)
                {
                    m_socketServer->SendPacket(requestHeader.m_connectionID, std::move(failResp), nullptr);
                }
            }
            return;
        }

        std::sort(servers.begin(), servers.end(),
                  [](const BasicResult &a, const BasicResult &b) { return a.Dist < b.Dist; });
        const std::size_t topKCount = (std::min)(static_cast<std::size_t>(settings->m_topK), servers.size());
        for (std::size_t i = 0; i < topKCount; i++)
        {
            auto &server = context->GetRemoteServers().at(servers[i].VID);
            if (RemoteMachineStatus::Connected != server->m_status)
            {
                continue;
            }
            remoteServers.push_back(server->m_connectionID);
        }
    }
    else
    {
        for (const auto &server : context->GetRemoteServers())
        {
            if (RemoteMachineStatus::Connected != server->m_status)
            {
                continue;
            }

            remoteServers.push_back(server->m_connectionID);
        }
    }

    std::shared_ptr<AggregatorExecutionContext> executionContext(
        new AggregatorExecutionContext(remoteServers.size(), requestHeader));

    if (remoteServers.empty())
    {
        AggregateResults(std::move(executionContext));
        return;
    }

    for (std::uint32_t i = 0; i < remoteServers.size(); ++i)
    {
        AggregatorCallback callback = [this, executionContext, i](Socket::RemoteSearchResult p_result) {
            executionContext->GetResult(i).reset(new Socket::RemoteSearchResult(std::move(p_result)));
            if (executionContext->IsCompletedAfterFinsh(1))
            {
                this->AggregateResults(std::move(executionContext));
            }
        };

        auto timeoutCallback = [](std::shared_ptr<AggregatorCallback> p_callback) {
            if (nullptr != p_callback)
            {
                Socket::RemoteSearchResult result;
                result.m_status = Socket::RemoteSearchResult::ResultStatus::Timeout;

                (*p_callback)(std::move(result));
            }
        };

        auto connectCallback = [callback](bool p_connectSucc) {
            if (!p_connectSucc)
            {
                Socket::RemoteSearchResult result;
                result.m_status = Socket::RemoteSearchResult::ResultStatus::FailedNetwork;

                callback(std::move(result));
            }
        };

        Socket::Packet packet;
        packet.Header().m_packetType = Socket::PacketType::SearchRequest;
        packet.Header().m_processStatus = Socket::PacketProcessStatus::Ok;
        packet.Header().m_bodyLength = p_packet.Header().m_bodyLength;
        packet.Header().m_connectionID = Socket::c_invalidConnectionID;

        if (!packet.AllocateBuffer(packet.Header().m_bodyLength))
        {
            connectCallback(false);
            continue;
        }

        packet.Header().m_resourceID =
            m_aggregatorCallbackManager.Add(std::make_shared<AggregatorCallback>(std::move(callback)),
                                            settings->m_searchTimeout, std::move(timeoutCallback));
        packet.Header().WriteBuffer(packet.HeaderBuffer());
        memcpy(packet.Body(), p_packet.Body(), packet.Header().m_bodyLength);

        m_socketClient->SendPacket(remoteServers[i], std::move(packet), connectCallback);
    }
}

void AggregatorService::SearchResponseHanlder(Socket::ConnectionID p_localConnectionID, Socket::Packet p_packet)
{
    const auto &settings = GetContext()->GetSettings();
    const bool validFraming =
        (p_packet.Header().m_processStatus == Socket::PacketProcessStatus::Ok &&
         p_packet.Header().m_bodyLength > 0 &&
         p_packet.Header().m_bodyLength <= settings->m_maxPacketBodySize &&
         nullptr != p_packet.Body() && nullptr != p_packet.BodyEnd());

    Socket::RemoteSearchResult result;
    bool parseFailed = false;
    if (!validFraming)
    {
        result.m_status = Socket::RemoteSearchResult::ResultStatus::FailedExecute;
        if (p_packet.Header().m_processStatus == Socket::PacketProcessStatus::Ok)
        {
            parseFailed = true;
        }
    }
    else if (result.Read(p_packet.Body(), p_packet.BodyEnd(), settings->m_maxIndexCount,
                         settings->m_maxResultCount) != p_packet.BodyEnd())
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                     "Rejected malformed SearchResponse from backend connection %u.\n", p_localConnectionID);
        result.m_status = Socket::RemoteSearchResult::ResultStatus::FailedExecute;
        result.m_allIndexResults.clear();
        parseFailed = true;
    }

    if (parseFailed && nullptr != m_socketClient)
    {
        m_socketClient->CloseConnection(p_localConnectionID);
    }

    auto callback = m_aggregatorCallbackManager.GetAndRemove(p_packet.Header().m_resourceID);
    if (nullptr == callback)
    {
        return;
    }

    (*callback)(std::move(result));
}

std::shared_ptr<AggregatorContext> AggregatorService::GetContext()
{
    // Add mutex if necessary.
    return m_aggregatorContext;
}

void AggregatorService::AggregateResults(std::shared_ptr<AggregatorExecutionContext> p_exectionContext)
{
    if (nullptr == p_exectionContext || nullptr == m_socketServer)
    {
        return;
    }

    Socket::Packet packet;
    packet.Header().m_packetType = Socket::PacketType::SearchResponse;
    packet.Header().m_processStatus = Socket::PacketProcessStatus::Ok;
    packet.Header().m_resourceID = p_exectionContext->GetRequestHeader().m_resourceID;

    Socket::RemoteSearchResult remoteResult;
    remoteResult.m_status = Socket::RemoteSearchResult::ResultStatus::Success;

    std::size_t resultNum = 0;
    for (std::size_t i = 0; i < p_exectionContext->GetServerNumber(); ++i)
    {
        const auto &result = p_exectionContext->GetResult(i);
        if (nullptr == result || Socket::RemoteSearchResult::ResultStatus::Success != result->m_status)
        {
            continue;
        }

        resultNum += result->m_allIndexResults.size();
    }

    remoteResult.m_allIndexResults.reserve(resultNum);
    for (std::size_t i = 0; i < p_exectionContext->GetServerNumber(); ++i)
    {
        const auto &result = p_exectionContext->GetResult(i);
        if (nullptr == result || Socket::RemoteSearchResult::ResultStatus::Success != result->m_status)
        {
            continue;
        }

        for (auto &indexRes : result->m_allIndexResults)
        {
            remoteResult.m_allIndexResults.emplace_back(std::move(indexRes));
        }
    }

    const std::size_t estSize = remoteResult.EstimateBufferSize();
    const std::uint32_t maxBodySize = GetContext()->GetSettings()->m_maxPacketBodySize;
    if (estSize > maxBodySize || !packet.AllocateBuffer(static_cast<std::uint32_t>(estSize)))
    {
        packet.Header().m_processStatus = Socket::PacketProcessStatus::Failed;
        packet.Header().m_bodyLength = 0;
        if (!packet.AllocateBuffer(0))
        {
            return;
        }
        packet.Header().WriteBuffer(packet.HeaderBuffer());
    }
    else
    {
        packet.Header().m_bodyLength = static_cast<std::uint32_t>(remoteResult.Write(packet.Body()) - packet.Body());
        packet.Header().WriteBuffer(packet.HeaderBuffer());
    }

    m_socketServer->SendPacket(p_exectionContext->GetRequestHeader().m_connectionID, std::move(packet), nullptr);
}

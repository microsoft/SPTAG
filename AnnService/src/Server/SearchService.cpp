// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "inc/Server/SearchService.h"
#include "inc/Helper/ArgumentsParser.h"
#include "inc/Helper/CommonHelper.h"
#include "inc/Server/SearchExecutor.h"
#include "inc/Socket/RemoteSearchQuery.h"

#include <iostream>

using namespace SPTAG;
using namespace SPTAG::Service;

namespace
{
namespace Local
{

class SerivceCmdOptions : public Helper::ArgumentsParser
{
  public:
    SerivceCmdOptions() : m_serveMode("interactive"), m_configFile("AnnService.ini"), m_logFile("")
    {
        AddOptionalOption(m_serveMode, "-m", "--mode", "Service mode, interactive or socket.");
        AddOptionalOption(m_configFile, "-c", "--config", "Service config file path.");
        AddOptionalOption(m_logFile, "-l", "--log", "Service log file path.");
    }

    virtual ~SerivceCmdOptions()
    {
    }

    std::string m_serveMode;

    std::string m_configFile;

    std::string m_logFile;
};

} // namespace Local

} // namespace

SearchService::SearchService()
    : m_initialized(false), m_shutdownSignals(m_ioContext), m_serveMode(ServeMode::Interactive)
{
}

SearchService::~SearchService()
{
}

bool SearchService::Initialize(int p_argNum, char *p_args[])
{
    Local::SerivceCmdOptions cmdOptions;
    if (!cmdOptions.Parse(p_argNum - 1, p_args + 1))
    {
        return false;
    }

    if (Helper::StrUtils::StrEqualIgnoreCase(cmdOptions.m_serveMode.c_str(), "interactive"))
    {
        m_serveMode = ServeMode::Interactive;
    }
    else if (Helper::StrUtils::StrEqualIgnoreCase(cmdOptions.m_serveMode.c_str(), "socket"))
    {
        m_serveMode = ServeMode::Socket;
    }
    else
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failed parse Serve Mode!\n");
        return false;
    }

    if (!cmdOptions.m_logFile.empty())
    {
        SetLogger(std::make_shared<Helper::FileLogger>(Helper::LogLevel::LL_Debug, cmdOptions.m_logFile.c_str()));
    }

    m_serviceContext.reset(new ServiceContext(cmdOptions.m_configFile));
    if (!m_serviceContext->IsInitialized())
    {
        return false;
    }

    if (ServeMode::Socket == m_serveMode)
    {
        const auto &settings = m_serviceContext->GetServiceSettings();
        if (nullptr == settings || (settings->m_authToken.empty() && !settings->m_allowUnauthenticated))
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                         "Authentication token is required in socket mode. Configure AuthToken in [Service] or set "
                         "AllowUnauthenticated=true only on a trusted isolated loopback interface.\n");
            return false;
        }
    }

    m_initialized = true;

    return m_initialized;
}

void SearchService::Run()
{
    if (!m_initialized)
    {
        return;
    }

    switch (m_serveMode)
    {
    case ServeMode::Interactive:
        RunInteractiveMode();
        break;

    case ServeMode::Socket:
        RunSocketMode();
        break;

    default:
        break;
    }
}

void SearchService::Stop()
{
    boost::system::error_code ec;
    m_shutdownSignals.cancel(ec);
    m_ioContext.stop();
}

std::uint16_t SearchService::GetListenPort() const
{
    return (nullptr != m_socketServer) ? m_socketServer->GetListenPort() : 0;
}

void SearchService::RunSocketMode()
{
    const auto &settings = m_serviceContext->GetServiceSettings();
    auto threadNum = max((SizeType)1, settings->m_threadNum);
    m_threadPool.reset(new boost::asio::thread_pool(threadNum));

    Socket::PacketHandlerMapPtr handlerMap(new Socket::PacketHandlerMap);
    handlerMap->emplace(Socket::PacketType::SearchRequest, [this](Socket::ConnectionID p_srcID,
                                                                  Socket::Packet p_packet) {
        boost::asio::post(*m_threadPool, std::bind(&SearchService::SearchHanlder, this, p_srcID, std::move(p_packet)));
    });

    m_socketServer.reset(new Socket::Server(settings->m_listenAddr, settings->m_listenPort, handlerMap,
                                            settings->m_socketThreadNum, settings->m_authToken,
                                            settings->m_allowUnauthenticated, settings->m_maxPacketBodySize));

    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Start to listen %s:%s ...\n",
                 settings->m_listenAddr.c_str(),
                 settings->m_listenPort.c_str());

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
    });

    m_ioContext.run();
    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "Start shutdown procedure.\n");

    m_socketServer.reset();
    m_threadPool->stop();
    m_threadPool->join();
}

void SearchService::RunInteractiveMode()
{
    const std::size_t bufferSize = 1 << 16;
    std::unique_ptr<char[]> inputBuffer(new char[bufferSize]);
    while (true)
    {
        std::cout << "Query: ";
        if (!fgets(inputBuffer.get(), bufferSize, stdin))
        {
            break;
        }

        auto callback = [](std::shared_ptr<SearchExecutionContext> p_exeContext) {
            std::cout << "Result:" << std::endl;
            if (nullptr == p_exeContext)
            {
                std::cout << "Not Executed." << std::endl;
                return;
            }

            const auto &results = p_exeContext->GetResults();
            for (const auto &result : results)
            {
                std::cout << "Index: " << result.m_indexName << std::endl;
                int idx = 0;
                for (const auto &res : result.m_results)
                {
                    std::cout << "------------------" << std::endl;
                    std::cout << "DocIndex: " << res.VID << " Distance: " << res.Dist;
                    if (result.m_results.WithMeta())
                    {
                        const auto &metadata = result.m_results.GetMetadata(idx);
                        std::cout << " MetaData: " << std::string((char *)metadata.Data(), metadata.Length());
                    }
                    std::cout << std::endl;
                    ++idx;
                }
            }
        };

        SearchExecutor executor(inputBuffer.get(), m_serviceContext, callback);
        executor.Execute();
    }
}

void SearchService::SearchHanlder(Socket::ConnectionID p_localConnectionID, Socket::Packet p_packet)
{
    const auto &settings = m_serviceContext->GetServiceSettings();
    if (p_packet.Header().m_bodyLength == 0 ||
        p_packet.Header().m_bodyLength > settings->m_maxPacketBodySize ||
        nullptr == p_packet.Body() || nullptr == p_packet.BodyEnd())
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Invalid search request packet with body length %u!\n",
                     p_packet.Header().m_bodyLength);
        if (nullptr != m_socketServer)
        {
            m_socketServer->CloseConnection(p_localConnectionID);
        }
        return;
    }

    if (Socket::c_invalidConnectionID == p_packet.Header().m_connectionID)
    {
        p_packet.Header().m_connectionID = p_localConnectionID;
    }

    Socket::RemoteQuery remoteQuery;
    if (remoteQuery.Read(p_packet.Body(), p_packet.BodyEnd(), settings->m_maxQueryLength) != p_packet.BodyEnd())
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failed to deserialize search request packet!\n");
        if (nullptr != m_socketServer)
        {
            m_socketServer->CloseConnection(p_localConnectionID);
        }
        return;
    }

    auto callback = std::bind(&SearchService::SearchHanlderCallback, this, std::placeholders::_1, std::move(p_packet));

    SearchExecutor executor(std::move(remoteQuery.m_queryString), m_serviceContext, callback);
    executor.Execute();
}

void SearchService::SearchHanlderCallback(std::shared_ptr<SearchExecutionContext> p_exeContext,
                                          Socket::Packet p_srcPacket)
{
    Socket::Packet ret;
    ret.Header().m_packetType = Socket::PacketType::SearchResponse;
    ret.Header().m_processStatus = Socket::PacketProcessStatus::Ok;
    ret.Header().m_connectionID = p_srcPacket.Header().m_connectionID;
    ret.Header().m_resourceID = p_srcPacket.Header().m_resourceID;

    if (nullptr == p_exeContext)
    {
        ret.Header().m_processStatus = Socket::PacketProcessStatus::Failed;
        ret.AllocateBuffer(0);
        ret.Header().WriteBuffer(ret.HeaderBuffer());
    }
    else
    {
        Socket::RemoteSearchResult remoteResult;
        remoteResult.m_status = Socket::RemoteSearchResult::ResultStatus::Success;
        remoteResult.m_allIndexResults.swap(p_exeContext->GetResults());
        const std::size_t estSize = remoteResult.EstimateBufferSize();
        const std::uint32_t maxBodySize = m_serviceContext->GetServiceSettings()->m_maxPacketBodySize;
        if (estSize > maxBodySize || !ret.AllocateBuffer(static_cast<std::uint32_t>(estSize)))
        {
            ret.Header().m_processStatus = Socket::PacketProcessStatus::Failed;
            ret.Header().m_bodyLength = 0;
            ret.AllocateBuffer(0);
            ret.Header().WriteBuffer(ret.HeaderBuffer());
        }
        else
        {
            auto bodyEnd = remoteResult.Write(ret.Body());
            ret.Header().m_bodyLength = static_cast<std::uint32_t>(bodyEnd - ret.Body());
            ret.Header().WriteBuffer(ret.HeaderBuffer());
        }
    }

    if (nullptr != m_socketServer && nullptr != ret.HeaderBuffer())
    {
        m_socketServer->SendPacket(p_srcPacket.Header().m_connectionID, std::move(ret), nullptr);
    }
}

// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "inc/Socket/Server.h"
#include "inc/Core/Common.h"

#include <exception>

using namespace SPTAG::Socket;

Server::Server(const std::string &p_address, const std::string &p_port, const PacketHandlerMapPtr &p_handlerMap,
               std::size_t p_threadNum, const std::string &p_authToken, bool p_allowUnauthenticated,
               std::uint32_t p_maxPacketBodySize)
    : m_ioContext(), m_acceptor(m_ioContext), m_connectionManager(new ConnectionManager),
      m_requestHandlerMap(p_handlerMap), m_authToken(p_authToken), m_allowUnauthenticated(p_allowUnauthenticated),
      m_maxPacketBodySize((0 == p_maxPacketBodySize || p_maxPacketBodySize > Packet::c_maxBodyCapacity)
                              ? Packet::c_defaultMaxBodySize
                              : p_maxPacketBodySize)
{
    if (m_authToken.empty() && !m_allowUnauthenticated)
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                     "Refusing to start unauthenticated socket server on %s:%s without explicit opt-out.\n",
                     p_address.c_str(), p_port.c_str());
        throw std::runtime_error("Authentication token required for socket server.");
    }

    boost::asio::ip::tcp::resolver resolver(m_ioContext);

    boost::system::error_code errCode;
    auto endPoints = resolver.resolve(p_address, p_port, errCode);
    if (errCode || endPoints.empty())
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failed to resolve %s %s, error: %s", p_address.c_str(),
                     p_port.c_str(), errCode.message().c_str());

        throw std::runtime_error("Failed to resolve address.");
    }

    boost::asio::ip::tcp::endpoint endpoint = *(endPoints.begin());
    m_acceptor.open(endpoint.protocol());
    m_acceptor.set_option(boost::asio::ip::tcp::acceptor::reuse_address(false));

    m_acceptor.bind(endpoint, errCode);
    if (errCode)
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failed to bind %s %s, error: %s", p_address.c_str(), p_port.c_str(),
                     errCode.message().c_str());

        throw std::runtime_error("Failed to bind port.");
    }

    m_acceptor.listen(boost::asio::socket_base::max_listen_connections, errCode);
    if (errCode)
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Failed to listen %s %s, error: %s", p_address.c_str(), p_port.c_str(),
                     errCode.message().c_str());

        throw std::runtime_error("Failed to listen port.");
    }

    StartAccept();

    const std::size_t threadCount = (0 == p_threadNum) ? 1 : p_threadNum;
    m_threadPool.reserve(threadCount);
    for (std::size_t i = 0; i < threadCount; ++i)
    {
        m_threadPool.emplace_back(std::move(std::thread([this]() { StartListen(); })));
    }
}

Server::~Server()
{
    boost::system::error_code errCode;
    m_acceptor.close(errCode);
    m_connectionManager->StopAll();
    while (!m_ioContext.stopped())
    {
        m_ioContext.stop();
    }

    for (auto &t : m_threadPool)
    {
        t.join();
    }
}

void Server::SetEventOnConnectionClose(std::function<void(ConnectionID)> p_event)
{
    m_connectionManager->SetEventOnRemoving(std::move(p_event));
}

void Server::StartAccept()
{
    m_acceptor.async_accept([this](boost::system::error_code p_ec, boost::asio::ip::tcp::socket p_socket) {
        if (!m_acceptor.is_open())
        {
            return;
        }

        if (!p_ec)
        {
            ConnectionSecurityOptions secOpts;
            secOpts.m_isServer = true;
            secOpts.m_authToken = m_authToken;
            secOpts.m_authenticated = (m_authToken.empty() && m_allowUnauthenticated);
            secOpts.m_maxPacketBodySize = m_maxPacketBodySize;

            m_connectionManager->AddConnection(std::move(p_socket), m_requestHandlerMap, 0, secOpts);
        }

        StartAccept();
    });
}

void Server::StartListen()
{
    m_ioContext.run();
}

void Server::SendPacket(ConnectionID p_connection, Packet p_packet, std::function<void(bool)> p_callback)
{
    auto connection = m_connectionManager->GetConnection(p_connection);
    if (nullptr != connection && connection->IsAuthenticated())
    {
        connection->AsyncSend(std::move(p_packet), std::move(p_callback));
    }
    else if (bool(p_callback))
    {
        p_callback(false);
    }
}

void Server::CloseConnection(ConnectionID p_connection)
{
    m_connectionManager->RemoveConnection(p_connection);
}

std::uint16_t Server::GetListenPort() const
{
    boost::system::error_code ec;
    const auto ep = m_acceptor.local_endpoint(ec);
    return ec ? 0 : ep.port();
}

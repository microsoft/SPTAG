// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "inc/Socket/Client.h"
#include "inc/Socket/Auth.h"

#include <cstring>
#include <limits>

using namespace SPTAG::Socket;

namespace
{
void SetSocketTimeouts(boost::asio::ip::tcp::socket &p_socket, std::uint32_t p_timeoutMs)
{
#ifdef _WIN32
    DWORD timeout = static_cast<DWORD>(p_timeoutMs);
    ::setsockopt(p_socket.native_handle(), SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&timeout),
                 sizeof(timeout));
    ::setsockopt(p_socket.native_handle(), SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char *>(&timeout),
                 sizeof(timeout));
#else
    struct timeval tv;
    tv.tv_sec = static_cast<long>(p_timeoutMs / 1000u);
    tv.tv_usec = static_cast<long>((p_timeoutMs % 1000u) * 1000u);
    ::setsockopt(p_socket.native_handle(), SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(p_socket.native_handle(), SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
}
} // namespace

Client::Client(const PacketHandlerMapPtr &p_handlerMap, std::size_t p_threadNum,
               std::uint32_t p_heartbeatIntervalSeconds, const std::string &p_authToken,
               std::uint32_t p_maxPacketBodySize)
    : m_stopped(false), m_heartbeatIntervalSeconds(p_heartbeatIntervalSeconds),
      m_maxPacketBodySize((0 == p_maxPacketBodySize || p_maxPacketBodySize > Packet::c_maxBodyCapacity)
                              ? Packet::c_defaultMaxBodySize
                              : p_maxPacketBodySize),
      m_authToken(p_authToken), m_ioContext(), m_deadlineTimer(m_ioContext),
      m_connectionManager(new ConnectionManager), c_requestHandlerMap(p_handlerMap)
{
    KeepIoContext();
    const std::size_t threadCount = (0 == p_threadNum) ? 1 : p_threadNum;
    m_threadPool.reserve(threadCount);
    for (std::size_t i = 0; i < threadCount; ++i)
    {
        m_threadPool.emplace_back(std::move(std::thread([this]() { m_ioContext.run(); })));
    }
}

Client::~Client()
{
    m_stopped = true;

    boost::system::error_code errCode;
    m_deadlineTimer.cancel(errCode);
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

ConnectionID Client::ConnectToServer(const std::string &p_address, const std::string &p_port, SPTAG::ErrorCode &p_ec,
                                     const std::string &p_authTokenOverride)
{
    boost::asio::ip::tcp::resolver resolver(m_ioContext);

    boost::system::error_code errCode;
    auto endPoints = resolver.resolve(p_address, p_port, errCode);
    if (errCode || endPoints.empty())
    {
        p_ec = ErrorCode::Socket_FailedResolveEndPoint;
        return c_invalidConnectionID;
    }

    boost::asio::ip::tcp::socket socket(m_ioContext);
    for (const auto &ep : endPoints)
    {
        errCode.clear();
        socket.connect(ep, errCode);
        if (!errCode)
        {
            break;
        }

        socket.close(errCode);
    }

    if (!socket.is_open())
    {
        p_ec = ErrorCode::Socket_FailedConnectToEndPoint;
        return c_invalidConnectionID;
    }

    std::string effectiveToken = p_authTokenOverride;
    if (effectiveToken.empty())
    {
        std::lock_guard<std::mutex> guard(m_authMutex);
        effectiveToken = m_authToken;
    }

    if (!effectiveToken.empty())
    {
        if (!PerformAuthHandshake(socket, effectiveToken))
        {
            boost::system::error_code closeEc;
            socket.shutdown(boost::asio::ip::tcp::socket::shutdown_both, closeEc);
            socket.close(closeEc);
            p_ec = ErrorCode::Socket_AuthenticationFailed;
            return c_invalidConnectionID;
        }
    }
    else
    {
        SetSocketTimeouts(socket, 5000);
        std::uint8_t firstByte = 0;
        boost::system::error_code peekEc;
        const std::size_t peeked =
            socket.receive(boost::asio::buffer(&firstByte, 1), boost::asio::socket_base::message_peek, peekEc);
        if (peekEc || 0 == peeked)
        {
            boost::system::error_code closeEc;
            socket.close(closeEc);
            p_ec = ErrorCode::Socket_FailedConnectToEndPoint;
            return c_invalidConnectionID;
        }
        if (static_cast<PacketType>(firstByte) == PacketType::AuthChallenge)
        {
            boost::system::error_code closeEc;
            socket.shutdown(boost::asio::ip::tcp::socket::shutdown_both, closeEc);
            socket.close(closeEc);
            p_ec = ErrorCode::Socket_AuthenticationFailed;
            return c_invalidConnectionID;
        }
        SetSocketTimeouts(socket, 0);
    }

    ConnectionSecurityOptions secOpts;
    secOpts.m_isServer = false;
    secOpts.m_authenticated = true;
    secOpts.m_authToken = effectiveToken;
    secOpts.m_maxPacketBodySize = m_maxPacketBodySize;

    p_ec = ErrorCode::Success;
    return m_connectionManager->AddConnection(std::move(socket), c_requestHandlerMap, m_heartbeatIntervalSeconds,
                                              secOpts);
}

void Client::AsyncConnectToServer(const std::string &p_address, const std::string &p_port, ConnectCallback p_callback,
                                  const std::string &p_authTokenOverride)
{
    boost::asio::post(m_ioContext, [this, p_address, p_port, p_callback, p_authTokenOverride]() {
        SPTAG::ErrorCode errCode;
        auto connID = ConnectToServer(p_address, p_port, errCode, p_authTokenOverride);
        if (bool(p_callback))
        {
            p_callback(connID, errCode);
        }
    });
}

void Client::SendPacket(ConnectionID p_connection, Packet p_packet, std::function<void(bool)> p_callback)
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

void Client::CloseConnection(ConnectionID p_connection)
{
    m_connectionManager->RemoveConnection(p_connection);
}

void Client::SetAuthToken(const std::string &p_authToken)
{
    std::lock_guard<std::mutex> guard(m_authMutex);
    m_authToken = p_authToken;
}

void Client::SetEventOnConnectionClose(std::function<void(ConnectionID)> p_event)
{
    m_connectionManager->SetEventOnRemoving(std::move(p_event));
}

void Client::KeepIoContext()
{
    if (m_stopped)
    {
        return;
    }

    m_deadlineTimer.expires_from_now(boost::posix_time::hours(24));
    m_deadlineTimer.async_wait([this](boost::system::error_code p_ec) {
        if (!p_ec)
        {
            this->KeepIoContext();
        }
    });
}

bool Client::PerformAuthHandshake(boost::asio::ip::tcp::socket &p_socket, const std::string &p_authToken)
{
    SetSocketTimeouts(p_socket, 5000);

    boost::system::error_code ec;
    std::uint8_t headerBuf[PacketHeader::c_bufferSize];
    boost::asio::read(p_socket, boost::asio::buffer(headerBuf, sizeof(headerBuf)), ec);
    if (ec)
    {
        return false;
    }

    PacketHeader challengeHeader;
    if (!challengeHeader.ReadBuffer(headerBuf, sizeof(headerBuf)) ||
        PacketType::AuthChallenge != challengeHeader.m_packetType ||
        Auth::c_authChallengeBodySize != challengeHeader.m_bodyLength)
    {
        return false;
    }

    std::uint8_t serverNonce[Auth::c_nonceSize];
    boost::asio::read(p_socket, boost::asio::buffer(serverNonce, sizeof(serverNonce)), ec);
    if (ec)
    {
        return false;
    }

    std::uint8_t clientNonce[Auth::c_nonceSize];
    if (!Auth::GenerateNonce(clientNonce, sizeof(clientNonce)))
    {
        return false;
    }

    std::uint8_t clientProof[Auth::c_digestSize];
    Auth::ComputeClientAuthProof(p_authToken, serverNonce, clientNonce, clientProof);

    Packet authReq;
    authReq.Header().m_packetType = PacketType::AuthRequest;
    authReq.Header().m_processStatus = PacketProcessStatus::Ok;
    authReq.Header().m_bodyLength = Auth::c_authRequestBodySize;
    authReq.Header().m_connectionID = c_invalidConnectionID;
    authReq.Header().m_resourceID = 1;
    if (!authReq.AllocateBuffer(Auth::c_authRequestBodySize))
    {
        return false;
    }
    std::memcpy(authReq.Body(), clientNonce, Auth::c_nonceSize);
    std::memcpy(authReq.Body() + Auth::c_nonceSize, clientProof, Auth::c_digestSize);
    authReq.Header().WriteBuffer(authReq.HeaderBuffer());

    boost::asio::write(p_socket, boost::asio::buffer(authReq.Buffer(), authReq.BufferLength()), ec);
    if (ec)
    {
        return false;
    }

    boost::asio::read(p_socket, boost::asio::buffer(headerBuf, sizeof(headerBuf)), ec);
    if (ec)
    {
        return false;
    }

    PacketHeader authRespHeader;
    if (!authRespHeader.ReadBuffer(headerBuf, sizeof(headerBuf)) ||
        PacketType::AuthResponse != authRespHeader.m_packetType ||
        PacketProcessStatus::Ok != authRespHeader.m_processStatus ||
        Auth::c_authResponseBodySize != authRespHeader.m_bodyLength)
    {
        return false;
    }

    std::uint8_t serverProof[Auth::c_digestSize];
    boost::asio::read(p_socket, boost::asio::buffer(serverProof, sizeof(serverProof)), ec);
    if (ec)
    {
        return false;
    }

    std::uint8_t expectedServerProof[Auth::c_digestSize];
    Auth::ComputeServerAuthProof(p_authToken, serverNonce, clientNonce, expectedServerProof);
    if (!Auth::ConstantTimeEqual(serverProof, expectedServerProof, Auth::c_digestSize))
    {
        return false;
    }

    SetSocketTimeouts(p_socket, 0);
    return true;
}

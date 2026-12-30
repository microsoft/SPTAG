// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "inc/Socket/Connection.h"
#include "inc/Core/Common.h"
#include "inc/Socket/ConnectionManager.h"

#include <boost/asio/bind_executor.hpp>
#include <boost/asio/placeholders.hpp>
#include <boost/asio/read.hpp>
#include <boost/asio/write.hpp>
#include <boost/bind.hpp>

#include <chrono>
#include <cstring>

using namespace SPTAG::Socket;

Connection::Connection(ConnectionID p_connectionID, boost::asio::ip::tcp::socket &&p_socket,
                       const PacketHandlerMapPtr &p_handlerMap, std::weak_ptr<ConnectionManager> p_connectionManager,
                       const ConnectionSecurityOptions &p_securityOptions)
    : c_connectionID(p_connectionID), m_remoteConnectionID(c_invalidConnectionID),
      c_connectionManager(std::move(p_connectionManager)), c_handlerMap(p_handlerMap), m_socket(std::move(p_socket)),
      m_strand((boost::asio::io_context &)m_socket.get_executor().context()),
      m_heartbeatTimer((boost::asio::io_context &)m_socket.get_executor().context()),
      m_isServer(p_securityOptions.m_isServer), m_authToken(p_securityOptions.m_authToken),
      m_maxPacketBodySize((0 == p_securityOptions.m_maxPacketBodySize ||
                           p_securityOptions.m_maxPacketBodySize > Packet::c_maxBodyCapacity)
                              ? Packet::c_defaultMaxBodySize
                              : p_securityOptions.m_maxPacketBodySize),
      m_authTimeoutSeconds(0 == p_securityOptions.m_authTimeoutSeconds ? 10 : p_securityOptions.m_authTimeoutSeconds),
      m_challengeSent(false), m_authenticated(p_securityOptions.m_authenticated), m_stopped(true),
      m_heartbeatStarted(false)
{
    std::memset(m_packetHeaderReadBuffer, 0, sizeof(m_packetHeaderReadBuffer));
    std::memset(m_serverNonce, 0, sizeof(m_serverNonce));
}

void Connection::Start()
{
    boost::system::error_code localEc;
    boost::system::error_code remoteEc;
    const auto localEp = m_socket.local_endpoint(localEc);
    const auto remoteEp = m_socket.remote_endpoint(remoteEc);
    SPTAGLIB_LOG(Helper::LogLevel::LL_Debug, "Connection Start, local: %u, remote: %s:%u\n",
                 localEc ? 0u : static_cast<uint32_t>(localEp.port()),
                 remoteEc ? "unknown" : remoteEp.address().to_string().c_str(),
                 remoteEc ? 0u : static_cast<uint32_t>(remoteEp.port()));

    if (!m_stopped.exchange(false))
    {
        return;
    }

    if (m_isServer && !m_authenticated)
    {
        if (!SendAuthChallenge())
        {
            OnConnectionFail(boost::asio::error::access_denied);
            return;
        }
        AsyncReadHeader();
        return;
    }

    if (!m_authenticated)
    {
        OnConnectionFail(boost::asio::error::access_denied);
        return;
    }

    SendRegister();
    AsyncReadHeader();
}

void Connection::Stop()
{
    boost::system::error_code localEc;
    boost::system::error_code remoteEc;
    const auto localEp = m_socket.local_endpoint(localEc);
    const auto remoteEp = m_socket.remote_endpoint(remoteEc);
    SPTAGLIB_LOG(Helper::LogLevel::LL_Debug, "Connection Stop, local: %u, remote: %s:%u\n",
                 localEc ? 0u : static_cast<uint32_t>(localEp.port()),
                 remoteEc ? "unknown" : remoteEp.address().to_string().c_str(),
                 remoteEc ? 0u : static_cast<uint32_t>(remoteEp.port()));

    if (m_stopped.exchange(true))
    {
        return;
    }

    boost::system::error_code errCode;
    m_heartbeatStarted.exchange(false);
    m_heartbeatTimer.cancel(errCode);

    m_socket.shutdown(boost::asio::ip::tcp::socket::shutdown_both, errCode);
    m_socket.close(errCode);
}

void Connection::StartHeartbeat(std::size_t p_intervalSeconds)
{
    if (m_stopped || !m_authenticated || m_heartbeatStarted.exchange(true))
    {
        return;
    }

    SendHeartbeat(p_intervalSeconds);
}

ConnectionID Connection::GetConnectionID() const
{
    return c_connectionID;
}

ConnectionID Connection::GetRemoteConnectionID() const
{
    return m_remoteConnectionID;
}

bool Connection::IsAuthenticated() const
{
    return m_authenticated;
}

void Connection::AsyncSend(Packet p_packet, std::function<void(bool)> p_callback)
{
    if (m_stopped || 0 == p_packet.BufferLength())
    {
        if (bool(p_callback))
        {
            p_callback(false);
        }

        return;
    }

    auto sharedThis = shared_from_this();
    boost::asio::post(m_strand, [sharedThis, p_packet, p_callback]() {
        if (sharedThis->m_stopped)
        {
            if (bool(p_callback))
            {
                p_callback(false);
            }
            return;
        }

        auto handler = [p_callback, p_packet, sharedThis](boost::system::error_code p_ec,
                                                          std::size_t p_bytesTransferred) {
            if (p_ec && boost::asio::error::operation_aborted != p_ec)
            {
                sharedThis->OnConnectionFail(p_ec);
            }

            if (bool(p_callback))
            {
                p_callback(!p_ec);
            }
        };

        boost::asio::async_write(sharedThis->m_socket, boost::asio::buffer(p_packet.Buffer(), p_packet.BufferLength()),
                                 std::move(handler));
    });
}

void Connection::AsyncReadHeader()
{
    if (m_stopped)
    {
        return;
    }

    auto sharedThis = shared_from_this();
    boost::asio::post(m_strand, [sharedThis]() {
        if (sharedThis->m_stopped)
        {
            return;
        }

        auto handler = boost::asio::bind_executor(
            sharedThis->m_strand,
            boost::bind(&Connection::HandleReadHeader, sharedThis, boost::asio::placeholders::error,
                        boost::asio::placeholders::bytes_transferred));

        boost::asio::async_read(sharedThis->m_socket, boost::asio::buffer(sharedThis->m_packetHeaderReadBuffer),
                                std::move(handler));
    });
}

void Connection::AsyncReadBody()
{
    if (m_stopped)
    {
        return;
    }

    auto sharedThis = shared_from_this();
    boost::asio::post(m_strand, [sharedThis]() {
        if (sharedThis->m_stopped)
        {
            return;
        }

        auto handler = boost::asio::bind_executor(
            sharedThis->m_strand,
            boost::bind(&Connection::HandleReadBody, sharedThis, boost::asio::placeholders::error,
                        boost::asio::placeholders::bytes_transferred));

        boost::asio::async_read(
            sharedThis->m_socket,
            boost::asio::buffer(sharedThis->m_packetRead.Body(), sharedThis->m_packetRead.Header().m_bodyLength),
            std::move(handler));
    });
}

void Connection::HandleReadHeader(boost::system::error_code p_ec, std::size_t p_bytesTransferred)
{
    if (!p_ec)
    {
        if (!m_packetRead.Header().ReadBuffer(m_packetHeaderReadBuffer, PacketHeader::c_bufferSize))
        {
            OnConnectionFail(boost::asio::error::invalid_argument);
            return;
        }

        const auto packetType = m_packetRead.Header().m_packetType;
        const auto bodyLength = m_packetRead.Header().m_bodyLength;

        if (PacketType::Undefined == packetType || PacketType::ResponseMask == packetType)
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Rejected packet with invalid type %u.\n",
                         static_cast<std::uint32_t>(packetType));
            OnConnectionFail(boost::asio::error::invalid_argument);
            return;
        }

        if (!m_authenticated)
        {
            if (!m_isServer || m_authToken.empty() || !m_challengeSent ||
                PacketType::AuthRequest != packetType ||
                Auth::c_authRequestBodySize != bodyLength)
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                             "Rejected unauthenticated packet (type=%u, bodyLength=%u).\n",
                             static_cast<std::uint32_t>(packetType), bodyLength);
                OnConnectionFail(boost::asio::error::access_denied);
                return;
            }
        }
        else
        {
            if (PacketType::AuthChallenge == packetType ||
                PacketType::AuthRequest == packetType ||
                PacketType::AuthChallengeResponse == packetType ||
                PacketType::AuthResponse == packetType)
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                             "Rejected unexpected authentication packet after handshake (type=%u).\n",
                             static_cast<std::uint32_t>(packetType));
                OnConnectionFail(boost::asio::error::invalid_argument);
                return;
            }
        }

        if (bodyLength > m_maxPacketBodySize)
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                         "Rejected packet with body length %u exceeding limit %u.\n",
                         bodyLength, m_maxPacketBodySize);
            OnConnectionFail(boost::asio::error::message_size);
            return;
        }

        if (bodyLength > 0)
        {
            if (!m_packetRead.AllocateBuffer(bodyLength))
            {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                             "Failed to allocate buffer for packet body length %u.\n", bodyLength);
                OnConnectionFail(boost::asio::error::no_buffer_space);
                return;
            }
            AsyncReadBody();
        }
        else
        {
            m_packetRead.AllocateBuffer(0);
            HandleReadBody(p_ec, p_bytesTransferred);
        }

        return;
    }
    else if (boost::asio::error::operation_aborted != p_ec)
    {
        OnConnectionFail(p_ec);
        return;
    }
}

void Connection::HandleReadBody(boost::system::error_code p_ec, std::size_t p_bytesTransferred)
{
    if (!p_ec)
    {
        const auto packetType = m_packetRead.Header().m_packetType;

        if (!m_authenticated)
        {
            if (PacketType::AuthRequest == packetType && HandleAuthRequest())
            {
                AsyncReadHeader();
            }
            else if (PacketType::AuthRequest != packetType)
            {
                OnConnectionFail(boost::asio::error::access_denied);
            }
            return;
        }

        bool foundHanlder = true;
        switch (packetType)
        {
        case PacketType::HeartbeatRequest:
            if (0 != m_packetRead.Header().m_bodyLength)
            {
                OnConnectionFail(boost::asio::error::invalid_argument);
                return;
            }
            HandleHeartbeatRequest();
            break;

        case PacketType::HeartbeatResponse:
            if (0 != m_packetRead.Header().m_bodyLength)
            {
                OnConnectionFail(boost::asio::error::invalid_argument);
                return;
            }
            break;

        case PacketType::RegisterRequest:
            if (0 != m_packetRead.Header().m_bodyLength)
            {
                OnConnectionFail(boost::asio::error::invalid_argument);
                return;
            }
            HandleRegisterRequest();
            break;

        case PacketType::RegisterResponse:
            if (0 != m_packetRead.Header().m_bodyLength)
            {
                OnConnectionFail(boost::asio::error::invalid_argument);
                return;
            }
            HandleRegisterResponse();
            break;

        default:
            foundHanlder = false;
            break;
        }

        if (nullptr != c_handlerMap)
        {
            auto iter = c_handlerMap->find(packetType);
            if (c_handlerMap->cend() != iter && bool(iter->second))
            {
                (iter->second)(c_connectionID, std::move(m_packetRead));
                foundHanlder = true;
            }
        }

        if (!foundHanlder)
        {
            HandleNoHandlerResponse();
        }

        AsyncReadHeader();
    }
    else if (boost::asio::error::operation_aborted != p_ec)
    {
        OnConnectionFail(p_ec);
        return;
    }
}

void Connection::SendHeartbeat(std::size_t p_intervalSeconds)
{
    if (m_stopped || !m_authenticated)
    {
        return;
    }

    Packet msg;
    msg.Header().m_packetType = PacketType::HeartbeatRequest;
    msg.Header().m_processStatus = PacketProcessStatus::Ok;
    msg.Header().m_connectionID = 0;

    if (msg.AllocateBuffer(0))
    {
        msg.Header().WriteBuffer(msg.HeaderBuffer());
        AsyncSend(std::move(msg), nullptr);
    }

    m_heartbeatTimer.expires_from_now(boost::posix_time::seconds(p_intervalSeconds));
    m_heartbeatTimer.async_wait([sharedThis = shared_from_this(), p_intervalSeconds](const boost::system::error_code &p_ec) {
        if (!p_ec && !sharedThis->m_stopped)
        {
            sharedThis->SendHeartbeat(p_intervalSeconds);
        }
    });
}

void Connection::SendRegister()
{
    Packet msg;
    msg.Header().m_packetType = PacketType::RegisterRequest;
    msg.Header().m_processStatus = PacketProcessStatus::Ok;
    msg.Header().m_connectionID = 0;

    if (msg.AllocateBuffer(0))
    {
        msg.Header().WriteBuffer(msg.HeaderBuffer());
        AsyncSend(std::move(msg), nullptr);
    }
}

bool Connection::SendAuthChallenge()
{
    if (m_authToken.empty() || !Auth::GenerateNonce(m_serverNonce, Auth::c_nonceSize))
    {
        return false;
    }

    Packet msg;
    msg.Header().m_packetType = PacketType::AuthChallenge;
    msg.Header().m_processStatus = PacketProcessStatus::Ok;
    msg.Header().m_connectionID = c_invalidConnectionID;
    msg.Header().m_resourceID = c_invalidResourceID;
    msg.Header().m_bodyLength = Auth::c_authChallengeBodySize;

    if (!msg.AllocateBuffer(Auth::c_authChallengeBodySize))
    {
        return false;
    }

    std::memcpy(msg.Body(), m_serverNonce, Auth::c_nonceSize);
    msg.Header().WriteBuffer(msg.HeaderBuffer());
    m_challengeSent = true;

    auto sharedThis = shared_from_this();
    m_heartbeatTimer.expires_from_now(boost::posix_time::seconds(m_authTimeoutSeconds));
    m_heartbeatTimer.async_wait([sharedThis](const boost::system::error_code &p_ec) {
        if (!p_ec && !sharedThis->m_stopped && !sharedThis->m_authenticated)
        {
            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Authentication timed out on connection %u.\n",
                         sharedThis->c_connectionID);
            sharedThis->OnConnectionFail(boost::asio::error::timed_out);
        }
    });

    AsyncSend(std::move(msg), nullptr);
    return true;
}

void Connection::HandleHeartbeatRequest()
{
    Packet msg;
    msg.Header().m_packetType = PacketType::HeartbeatResponse;
    msg.Header().m_processStatus = PacketProcessStatus::Ok;

    if (!msg.AllocateBuffer(0))
    {
        return;
    }

    if (0 == m_packetRead.Header().m_connectionID || c_connectionID == m_packetRead.Header().m_connectionID)
    {
        msg.Header().m_connectionID = c_connectionID;
        msg.Header().WriteBuffer(msg.HeaderBuffer());

        AsyncSend(std::move(msg), nullptr);
    }
    else
    {
        msg.Header().m_connectionID = m_packetRead.Header().m_connectionID;
        msg.Header().WriteBuffer(msg.HeaderBuffer());

        auto mgr = c_connectionManager.lock();
        if (nullptr != mgr)
        {
            auto con = mgr->GetConnection(m_packetRead.Header().m_connectionID);
            if (nullptr != con && con->IsAuthenticated())
            {
                con->AsyncSend(std::move(msg), nullptr);
            }
        }
    }
}

void Connection::HandleRegisterRequest()
{
    Packet msg;
    msg.Header().m_packetType = PacketType::RegisterResponse;
    msg.Header().m_processStatus = PacketProcessStatus::Ok;
    msg.Header().m_connectionID = c_connectionID;
    msg.Header().m_resourceID = m_packetRead.Header().m_resourceID;

    if (msg.AllocateBuffer(0))
    {
        msg.Header().WriteBuffer(msg.HeaderBuffer());
        AsyncSend(std::move(msg), nullptr);
    }
}

void Connection::HandleRegisterResponse()
{
    m_remoteConnectionID = m_packetRead.Header().m_connectionID;
}

bool Connection::HandleAuthRequest()
{
    if (m_authenticated || !m_isServer || !m_challengeSent || m_authToken.empty())
    {
        OnConnectionFail(boost::asio::error::access_denied);
        return false;
    }

    const std::uint8_t *body = m_packetRead.Body();
    const std::uint8_t *bodyEnd = m_packetRead.BodyEnd();
    if (nullptr == body || nullptr == bodyEnd ||
        static_cast<std::size_t>(bodyEnd - body) != Auth::c_authRequestBodySize)
    {
        OnConnectionFail(boost::asio::error::invalid_argument);
        return false;
    }

    const std::uint8_t *clientNonce = body;
    const std::uint8_t *clientProof = body + Auth::c_nonceSize;

    std::uint8_t expectedProof[Auth::c_digestSize];
    Auth::ComputeClientAuthProof(m_authToken, m_serverNonce, clientNonce, expectedProof);

    if (!Auth::ConstantTimeEqual(clientProof, expectedProof, Auth::c_digestSize))
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Client authentication failed on connection %u.\n", c_connectionID);

        Packet failMsg;
        failMsg.Header().m_packetType = PacketType::AuthResponse;
        failMsg.Header().m_processStatus = PacketProcessStatus::Failed;
        failMsg.Header().m_connectionID = c_invalidConnectionID;
        failMsg.Header().m_resourceID = m_packetRead.Header().m_resourceID;
        failMsg.Header().m_bodyLength = 0;

        if (failMsg.AllocateBuffer(0))
        {
            failMsg.Header().WriteBuffer(failMsg.HeaderBuffer());
            auto sharedThis = shared_from_this();
            AsyncSend(std::move(failMsg), [sharedThis](bool) {
                sharedThis->OnConnectionFail(boost::asio::error::access_denied);
            });
        }
        else
        {
            OnConnectionFail(boost::asio::error::access_denied);
        }
        return false;
    }

    boost::system::error_code timerEc;
    m_heartbeatTimer.cancel(timerEc);
    m_authenticated = true;

    std::uint8_t serverProof[Auth::c_digestSize];
    Auth::ComputeServerAuthProof(m_authToken, m_serverNonce, clientNonce, serverProof);

    Packet okMsg;
    okMsg.Header().m_packetType = PacketType::AuthResponse;
    okMsg.Header().m_processStatus = PacketProcessStatus::Ok;
    okMsg.Header().m_connectionID = c_connectionID;
    okMsg.Header().m_resourceID = m_packetRead.Header().m_resourceID;
    okMsg.Header().m_bodyLength = Auth::c_authResponseBodySize;

    if (!okMsg.AllocateBuffer(Auth::c_authResponseBodySize))
    {
        OnConnectionFail(boost::asio::error::no_buffer_space);
        return false;
    }

    std::memcpy(okMsg.Body(), serverProof, Auth::c_digestSize);
    okMsg.Header().WriteBuffer(okMsg.HeaderBuffer());

    AsyncSend(std::move(okMsg), nullptr);
    SendRegister();
    return true;
}

void Connection::HandleNoHandlerResponse()
{
    auto packetType = m_packetRead.Header().m_packetType;
    if (!PacketTypeHelper::IsRequestPacket(packetType))
    {
        return;
    }

    Packet msg;
    msg.Header().m_packetType = PacketTypeHelper::GetCrosspondingResponseType(packetType);
    msg.Header().m_processStatus = PacketProcessStatus::Dropped;
    msg.Header().m_connectionID = c_connectionID;
    msg.Header().m_resourceID = m_packetRead.Header().m_resourceID;

    if (msg.AllocateBuffer(0))
    {
        msg.Header().WriteBuffer(msg.HeaderBuffer());
        AsyncSend(std::move(msg), nullptr);
    }
}

void Connection::OnConnectionFail(const boost::system::error_code &p_ec)
{
    Stop();
    auto mgr = c_connectionManager.lock();
    if (nullptr != mgr)
    {
        mgr->RemoveConnection(c_connectionID);
    }
}

// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "inc/Socket/Packet.h"
#include "inc/Socket/SimpleSerialization.h"

#include <cstring>
#include <new>
#include <type_traits>

using namespace SPTAG::Socket;

PacketHeader::PacketHeader()
    : m_packetType(PacketType::Undefined), m_processStatus(PacketProcessStatus::Ok), m_bodyLength(0),
      m_connectionID(c_invalidConnectionID), m_resourceID(c_invalidResourceID)
{
}

PacketHeader::PacketHeader(PacketHeader &&p_right)
    : m_packetType(std::move(p_right.m_packetType)), m_processStatus(std::move(p_right.m_processStatus)),
      m_bodyLength(std::move(p_right.m_bodyLength)), m_connectionID(std::move(p_right.m_connectionID)),
      m_resourceID(std::move(p_right.m_resourceID))
{
}

PacketHeader::PacketHeader(const PacketHeader &p_right)
    : m_packetType(p_right.m_packetType), m_processStatus(p_right.m_processStatus), m_bodyLength(p_right.m_bodyLength),
      m_connectionID(p_right.m_connectionID), m_resourceID(p_right.m_resourceID)
{
}

std::size_t PacketHeader::WriteBuffer(std::uint8_t *p_buffer)
{
    if (nullptr == p_buffer)
    {
        return 0;
    }

    std::memset(p_buffer, 0, c_bufferSize);
    std::uint8_t *buff = p_buffer;
    buff = SimpleSerialization::SimpleWriteBuffer(m_packetType, buff);
    buff = SimpleSerialization::SimpleWriteBuffer(m_processStatus, buff);
    buff = SimpleSerialization::SimpleWriteBuffer(m_bodyLength, buff);
    buff = SimpleSerialization::SimpleWriteBuffer(m_connectionID, buff);
    buff = SimpleSerialization::SimpleWriteBuffer(m_resourceID, buff);

    return static_cast<std::size_t>(buff - p_buffer);
}

bool PacketHeader::ReadBuffer(const std::uint8_t *p_buffer, std::size_t p_bufferLength)
{
    if (nullptr == p_buffer || p_bufferLength < c_bufferSize)
    {
        m_packetType = PacketType::Undefined;
        m_processStatus = PacketProcessStatus::Failed;
        m_bodyLength = 0;
        m_connectionID = c_invalidConnectionID;
        m_resourceID = c_invalidResourceID;
        return false;
    }

    const std::uint8_t *buff = p_buffer;
    const std::uint8_t *end = p_buffer + p_bufferLength;
    buff = SimpleSerialization::SimpleReadBuffer(buff, end, m_packetType);
    buff = SimpleSerialization::SimpleReadBuffer(buff, end, m_processStatus);
    buff = SimpleSerialization::SimpleReadBuffer(buff, end, m_bodyLength);
    buff = SimpleSerialization::SimpleReadBuffer(buff, end, m_connectionID);
    buff = SimpleSerialization::SimpleReadBuffer(buff, end, m_resourceID);

    return nullptr != buff;
}

Packet::Packet() : m_bufferCapacity(0)
{
}

Packet::Packet(Packet &&p_right)
    : m_header(std::move(p_right.m_header)), m_buffer(std::move(p_right.m_buffer)),
      m_bufferCapacity(std::move(p_right.m_bufferCapacity))
{
    p_right.m_bufferCapacity = 0;
}

Packet::Packet(const Packet &p_right)
    : m_header(p_right.m_header), m_buffer(p_right.m_buffer), m_bufferCapacity(p_right.m_bufferCapacity)
{
}

PacketHeader &Packet::Header()
{
    return m_header;
}

const PacketHeader &Packet::Header() const
{
    return m_header;
}

std::uint8_t *Packet::HeaderBuffer() const
{
    return m_buffer.get();
}

std::uint8_t *Packet::Body() const
{
    if (nullptr != m_buffer && PacketHeader::c_bufferSize < m_bufferCapacity)
    {
        return m_buffer.get() + PacketHeader::c_bufferSize;
    }

    return nullptr;
}

std::uint8_t *Packet::BodyEnd() const
{
    if (nullptr == m_buffer || m_bufferCapacity < PacketHeader::c_bufferSize)
    {
        return nullptr;
    }

    const std::uint32_t bodyCap = m_bufferCapacity - static_cast<std::uint32_t>(PacketHeader::c_bufferSize);
    if (m_header.m_bodyLength > bodyCap)
    {
        return nullptr;
    }

    if (0 == bodyCap)
    {
        return nullptr;
    }

    return m_buffer.get() + PacketHeader::c_bufferSize + m_header.m_bodyLength;
}

std::uint8_t *Packet::Buffer() const
{
    return m_buffer.get();
}

std::uint32_t Packet::BufferLength() const
{
    if (nullptr == m_buffer || m_bufferCapacity < PacketHeader::c_bufferSize)
    {
        return 0;
    }

    const std::uint32_t bodyCap = m_bufferCapacity - static_cast<std::uint32_t>(PacketHeader::c_bufferSize);
    if (m_header.m_bodyLength > bodyCap)
    {
        return 0;
    }

    return static_cast<std::uint32_t>(PacketHeader::c_bufferSize) + m_header.m_bodyLength;
}

std::uint32_t Packet::BufferCapacity() const
{
    return m_bufferCapacity;
}

bool Packet::AllocateBuffer(std::uint32_t p_bodyCapacity)
{
    if (p_bodyCapacity > c_maxBodyCapacity)
    {
        m_buffer.reset();
        m_bufferCapacity = 0;
        return false;
    }

    const std::size_t totalCapacity = PacketHeader::c_bufferSize + static_cast<std::size_t>(p_bodyCapacity);
    if (totalCapacity > static_cast<std::size_t>((std::numeric_limits<std::uint32_t>::max)()))
    {
        m_buffer.reset();
        m_bufferCapacity = 0;
        return false;
    }

    std::shared_ptr<std::uint8_t> newBuffer(new (std::nothrow) std::uint8_t[totalCapacity],
                                            std::default_delete<std::uint8_t[]>());
    if (nullptr == newBuffer)
    {
        m_buffer.reset();
        m_bufferCapacity = 0;
        return false;
    }

    std::memset(newBuffer.get(), 0, PacketHeader::c_bufferSize);
    m_buffer = std::move(newBuffer);
    m_bufferCapacity = static_cast<std::uint32_t>(totalCapacity);
    return true;
}

bool PacketTypeHelper::IsRequestPacket(PacketType p_type)
{
    if (PacketType::Undefined == p_type || PacketType::ResponseMask == p_type)
    {
        return false;
    }

    return (static_cast<std::uint8_t>(p_type) & static_cast<std::uint8_t>(PacketType::ResponseMask)) == 0;
}

bool PacketTypeHelper::IsResponsePacket(PacketType p_type)
{
    if (PacketType::Undefined == p_type || PacketType::ResponseMask == p_type)
    {
        return false;
    }

    return (static_cast<std::uint8_t>(p_type) & static_cast<std::uint8_t>(PacketType::ResponseMask)) != 0;
}

PacketType PacketTypeHelper::GetCrosspondingResponseType(PacketType p_type)
{
    if (PacketType::Undefined == p_type || PacketType::ResponseMask == p_type)
    {
        return PacketType::Undefined;
    }

    auto ret = static_cast<std::uint8_t>(p_type) | static_cast<std::uint8_t>(PacketType::ResponseMask);
    return static_cast<PacketType>(ret);
}

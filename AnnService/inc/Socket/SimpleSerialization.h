// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef _SPTAG_SOCKET_SIMPLESERIALIZATION_H_
#define _SPTAG_SOCKET_SIMPLESERIALIZATION_H_

#include "inc/Core/CommonDataStructure.h"

#include <type_traits>
#include <cstdint>
#include <memory>
#include <cstring>

namespace SPTAG
{
namespace Socket
{
namespace SimpleSerialization
{

    template<typename T>
    inline std::uint8_t*
    SimpleWriteBuffer(const T& p_val, std::uint8_t* p_buffer)
    {
        static_assert(std::is_fundamental<T>::value || std::is_enum<T>::value,
                      "Only applied for fundanmental type.");

        std::memcpy(p_buffer, &p_val, sizeof(T));
        return p_buffer + sizeof(T);
    }


    template<typename T>
    inline const std::uint8_t*
    SimpleReadBuffer(const std::uint8_t* p_buffer, const std::uint8_t* p_end, T& p_val)
    {
        static_assert(std::is_fundamental<T>::value || std::is_enum<T>::value,
                      "Only applied for fundanmental type.");

        if (nullptr == p_buffer || nullptr == p_end || p_buffer > p_end ||
            static_cast<std::size_t>(p_end - p_buffer) < sizeof(T))
        {
            return nullptr;
        }

        std::memcpy(&p_val, p_buffer, sizeof(T));
        return p_buffer + sizeof(T);
    }


    template<typename T>
    inline std::size_t
    EstimateBufferSize(const T& p_val)
    {
        static_assert(std::is_fundamental<T>::value || std::is_enum<T>::value,
                      "Only applied for fundanmental type.");

        return sizeof(T);
    }


    template<>
    inline std::uint8_t*
    SimpleWriteBuffer<std::string>(const std::string& p_val, std::uint8_t* p_buffer)
    {
        p_buffer = SimpleWriteBuffer(static_cast<std::uint32_t>(p_val.size()), p_buffer);

        if (!p_val.empty())
        {
            std::memcpy(p_buffer, p_val.data(), p_val.size());
        }
        return p_buffer + p_val.size();
    }


    template<>
    inline const std::uint8_t*
    SimpleReadBuffer<std::string>(const std::uint8_t* p_buffer, const std::uint8_t* p_end, std::string& p_val)
    {
        p_val.clear();
        std::uint32_t len = 0;
        p_buffer = SimpleReadBuffer(p_buffer, p_end, len);
        if (nullptr == p_buffer)
        {
            return nullptr;
        }

        if (static_cast<std::size_t>(p_end - p_buffer) < static_cast<std::size_t>(len))
        {
            return nullptr;
        }

        if (len > 0)
        {
            p_val.assign(reinterpret_cast<const char*>(p_buffer), len);
        }

        return p_buffer + len;
    }


    template<>
    inline std::size_t
    EstimateBufferSize<std::string>(const std::string& p_val)
    {
        return sizeof(std::uint32_t) + p_val.size();
    }


    template<>
    inline std::uint8_t*
    SimpleWriteBuffer<ByteArray>(const ByteArray& p_val, std::uint8_t* p_buffer)
    {
        p_buffer = SimpleWriteBuffer(static_cast<std::uint32_t>(p_val.Length()), p_buffer);

        if (p_val.Length() > 0 && nullptr != p_val.Data())
        {
            std::memcpy(p_buffer, p_val.Data(), p_val.Length());
        }
        return p_buffer + p_val.Length();
    }


    template<>
    inline const std::uint8_t*
    SimpleReadBuffer<ByteArray>(const std::uint8_t* p_buffer, const std::uint8_t* p_end, ByteArray& p_val)
    {
        p_val.Clear();
        std::uint32_t len = 0;
        p_buffer = SimpleReadBuffer(p_buffer, p_end, len);
        if (nullptr == p_buffer)
        {
            return nullptr;
        }

        if (static_cast<std::size_t>(p_end - p_buffer) < static_cast<std::size_t>(len))
        {
            return nullptr;
        }

        if (len > 0)
        {
            p_val = ByteArray::Alloc(len);
            std::memcpy(p_val.Data(), p_buffer, len);
        }

        return p_buffer + len;
    }


    template<>
    inline std::size_t
    EstimateBufferSize<ByteArray>(const ByteArray& p_val)
    {
        return sizeof(std::uint32_t) + p_val.Length();
    }


    template<typename T>
    inline std::uint8_t*
    SimpleWriteSharedPtrBuffer(const std::shared_ptr<T>& p_val, std::uint8_t* p_buffer)
    {
        if (nullptr == p_val)
        {
            return SimpleWriteBuffer(false, p_buffer);
        }

        p_buffer = SimpleWriteBuffer(true, p_buffer);
        p_buffer = SimpleWriteBuffer(*p_val, p_buffer);
        return p_buffer;
    }


    template<typename T>
    inline const std::uint8_t*
    SimpleReadSharedPtrBuffer(const std::uint8_t* p_buffer, const std::uint8_t* p_end, std::shared_ptr<T>& p_val)
    {
        static_assert(sizeof(bool) == sizeof(std::uint8_t), "Unexpected bool size.");
        p_val.reset();
        std::uint8_t rawFlag = 0;
        p_buffer = SimpleReadBuffer(p_buffer, p_end, rawFlag);
        if (nullptr == p_buffer || rawFlag > 1)
        {
            return nullptr;
        }

        if (0 != rawFlag)
        {
            std::shared_ptr<T> tmp(new T);
            p_buffer = SimpleReadBuffer(p_buffer, p_end, *tmp);
            if (nullptr == p_buffer)
            {
                return nullptr;
            }
            p_val = std::move(tmp);
        }

        return p_buffer;
    }


    template<typename T>
    inline std::size_t
    EstimateSharedPtrBufferSize(const std::shared_ptr<T>& p_val)
    {
        return sizeof(bool) + (nullptr == p_val ? 0 : EstimateBufferSize(*p_val));
    }

} // namespace SimpleSerialization
} // namespace SPTAG
} // namespace Socket

#endif // _SPTAG_SOCKET_SIMPLESERIALIZATION_H_

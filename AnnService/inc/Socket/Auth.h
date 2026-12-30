// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef _SPTAG_SOCKET_AUTH_H_
#define _SPTAG_SOCKET_AUTH_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <string>

namespace SPTAG
{
namespace Socket
{
namespace Auth
{

static constexpr std::size_t c_nonceSize = 32;
static constexpr std::size_t c_digestSize = 32;
static constexpr std::uint32_t c_authChallengeBodySize = static_cast<std::uint32_t>(c_nonceSize);
static constexpr std::uint32_t c_authRequestBodySize = static_cast<std::uint32_t>(c_nonceSize + c_digestSize);
static constexpr std::uint32_t c_authResponseBodySize = static_cast<std::uint32_t>(c_digestSize);

class Sha256
{
public:
    Sha256()
    {
        Reset();
    }

    void Reset()
    {
        m_state[0] = 0x6a09e667u;
        m_state[1] = 0xbb67ae85u;
        m_state[2] = 0x3c6ef372u;
        m_state[3] = 0xa54ff53au;
        m_state[4] = 0x510e527fu;
        m_state[5] = 0x9b05688cu;
        m_state[6] = 0x1f83d9abu;
        m_state[7] = 0x5be0cd19u;
        m_bitLen = 0;
        m_bufferLen = 0;
    }

    void Update(const std::uint8_t* p_data, std::size_t p_len)
    {
        if (nullptr == p_data || 0 == p_len)
        {
            return;
        }

        for (std::size_t i = 0; i < p_len; ++i)
        {
            m_buffer[m_bufferLen++] = p_data[i];
            if (64 == m_bufferLen)
            {
                Transform(m_buffer);
                m_bitLen += 512;
                m_bufferLen = 0;
            }
        }
    }

    void Final(std::uint8_t p_digest[c_digestSize])
    {
        std::size_t i = m_bufferLen;

        if (m_bufferLen < 56)
        {
            m_buffer[i++] = 0x80u;
            while (i < 56)
            {
                m_buffer[i++] = 0x00u;
            }
        }
        else
        {
            m_buffer[i++] = 0x80u;
            while (i < 64)
            {
                m_buffer[i++] = 0x00u;
            }
            Transform(m_buffer);
            std::memset(m_buffer, 0, 56);
        }

        m_bitLen += static_cast<std::uint64_t>(m_bufferLen) * 8u;
        m_buffer[63] = static_cast<std::uint8_t>(m_bitLen);
        m_buffer[62] = static_cast<std::uint8_t>(m_bitLen >> 8);
        m_buffer[61] = static_cast<std::uint8_t>(m_bitLen >> 16);
        m_buffer[60] = static_cast<std::uint8_t>(m_bitLen >> 24);
        m_buffer[59] = static_cast<std::uint8_t>(m_bitLen >> 32);
        m_buffer[58] = static_cast<std::uint8_t>(m_bitLen >> 40);
        m_buffer[57] = static_cast<std::uint8_t>(m_bitLen >> 48);
        m_buffer[56] = static_cast<std::uint8_t>(m_bitLen >> 56);
        Transform(m_buffer);

        for (std::size_t j = 0; j < 4; ++j)
        {
            p_digest[j]      = static_cast<std::uint8_t>((m_state[0] >> (24 - j * 8)) & 0xffu);
            p_digest[j + 4]  = static_cast<std::uint8_t>((m_state[1] >> (24 - j * 8)) & 0xffu);
            p_digest[j + 8]  = static_cast<std::uint8_t>((m_state[2] >> (24 - j * 8)) & 0xffu);
            p_digest[j + 12] = static_cast<std::uint8_t>((m_state[3] >> (24 - j * 8)) & 0xffu);
            p_digest[j + 16] = static_cast<std::uint8_t>((m_state[4] >> (24 - j * 8)) & 0xffu);
            p_digest[j + 20] = static_cast<std::uint8_t>((m_state[5] >> (24 - j * 8)) & 0xffu);
            p_digest[j + 24] = static_cast<std::uint8_t>((m_state[6] >> (24 - j * 8)) & 0xffu);
            p_digest[j + 28] = static_cast<std::uint8_t>((m_state[7] >> (24 - j * 8)) & 0xffu);
        }
    }

    static void Compute(const std::uint8_t* p_data, std::size_t p_len, std::uint8_t p_digest[c_digestSize])
    {
        Sha256 ctx;
        ctx.Update(p_data, p_len);
        ctx.Final(p_digest);
    }

private:
    static inline std::uint32_t RotR(std::uint32_t x, std::uint32_t n)
    {
        return (x >> n) | (x << (32u - n));
    }

    void Transform(const std::uint8_t p_block[64])
    {
        static const std::uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };

        std::uint32_t w[64];
        for (std::size_t i = 0, j = 0; i < 16; ++i, j += 4)
        {
            w[i] = (static_cast<std::uint32_t>(p_block[j]) << 24) |
                   (static_cast<std::uint32_t>(p_block[j + 1]) << 16) |
                   (static_cast<std::uint32_t>(p_block[j + 2]) << 8) |
                   static_cast<std::uint32_t>(p_block[j + 3]);
        }
        for (std::size_t i = 16; i < 64; ++i)
        {
            const std::uint32_t s0 = RotR(w[i - 15], 7) ^ RotR(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = RotR(w[i - 2], 17) ^ RotR(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        std::uint32_t a = m_state[0];
        std::uint32_t b = m_state[1];
        std::uint32_t c = m_state[2];
        std::uint32_t d = m_state[3];
        std::uint32_t e = m_state[4];
        std::uint32_t f = m_state[5];
        std::uint32_t g = m_state[6];
        std::uint32_t h = m_state[7];

        for (std::size_t i = 0; i < 64; ++i)
        {
            const std::uint32_t s1 = RotR(e, 6) ^ RotR(e, 11) ^ RotR(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t temp1 = h + s1 + ch + k[i] + w[i];
            const std::uint32_t s0 = RotR(a, 2) ^ RotR(a, 13) ^ RotR(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = s0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        m_state[0] += a;
        m_state[1] += b;
        m_state[2] += c;
        m_state[3] += d;
        m_state[4] += e;
        m_state[5] += f;
        m_state[6] += g;
        m_state[7] += h;
    }

    std::uint32_t m_state[8];
    std::uint64_t m_bitLen;
    std::size_t m_bufferLen;
    std::uint8_t m_buffer[64];
};

inline void HmacSha256(const std::uint8_t* p_key,
                       std::size_t p_keyLen,
                       const std::uint8_t* p_msg,
                       std::size_t p_msgLen,
                       std::uint8_t p_out[c_digestSize])
{
    std::uint8_t keyBlock[64];
    std::memset(keyBlock, 0, sizeof(keyBlock));

    if (p_keyLen > 64)
    {
        Sha256::Compute(p_key, p_keyLen, keyBlock);
    }
    else if (p_keyLen > 0 && nullptr != p_key)
    {
        std::memcpy(keyBlock, p_key, p_keyLen);
    }

    std::uint8_t ipad[64];
    std::uint8_t opad[64];
    for (std::size_t i = 0; i < 64; ++i)
    {
        ipad[i] = static_cast<std::uint8_t>(keyBlock[i] ^ 0x36u);
        opad[i] = static_cast<std::uint8_t>(keyBlock[i] ^ 0x5cu);
    }

    std::uint8_t innerHash[c_digestSize];
    Sha256 inner;
    inner.Update(ipad, sizeof(ipad));
    inner.Update(p_msg, p_msgLen);
    inner.Final(innerHash);

    Sha256 outer;
    outer.Update(opad, sizeof(opad));
    outer.Update(innerHash, sizeof(innerHash));
    outer.Final(p_out);

    volatile std::uint8_t* wipe = keyBlock;
    for (std::size_t i = 0; i < sizeof(keyBlock); ++i)
    {
        wipe[i] = 0;
    }
}

inline bool ConstantTimeEqual(const std::uint8_t* p_left, const std::uint8_t* p_right, std::size_t p_len)
{
    if (nullptr == p_left || nullptr == p_right)
    {
        return false;
    }

    volatile std::uint8_t diff = 0;
    for (std::size_t i = 0; i < p_len; ++i)
    {
        diff = static_cast<std::uint8_t>(diff | (p_left[i] ^ p_right[i]));
    }

    return 0 == diff;
}

inline bool GenerateNonce(std::uint8_t* p_out, std::size_t p_len)
{
    if (nullptr == p_out || 0 == p_len)
    {
        return false;
    }

#ifndef _WIN32
    std::ifstream urandom("/dev/urandom", std::ios::in | std::ios::binary);
    if (urandom.is_open())
    {
        urandom.read(reinterpret_cast<char*>(p_out), static_cast<std::streamsize>(p_len));
        if (static_cast<std::size_t>(urandom.gcount()) == p_len)
        {
            return true;
        }
    }
#endif

    try
    {
        std::random_device rd;
        std::size_t offset = 0;
        while (offset < p_len)
        {
            const unsigned int val = rd();
            const std::size_t chunk = (p_len - offset < sizeof(val)) ? (p_len - offset) : sizeof(val);
            std::memcpy(p_out + offset, &val, chunk);
            offset += chunk;
        }
        return true;
    }
    catch (...)
    {
        return false;
    }
}

inline void ComputeHandshakeProof(const std::string& p_token,
                                  const char* p_label,
                                  const std::uint8_t p_serverNonce[c_nonceSize],
                                  const std::uint8_t p_clientNonce[c_nonceSize],
                                  std::uint8_t p_outProof[c_digestSize])
{
    const std::size_t labelLen = std::strlen(p_label);
    std::uint8_t message[64 + c_nonceSize * 2];
    std::memcpy(message, p_label, labelLen);
    std::memcpy(message + labelLen, p_serverNonce, c_nonceSize);
    std::memcpy(message + labelLen + c_nonceSize, p_clientNonce, c_nonceSize);

    HmacSha256(reinterpret_cast<const std::uint8_t*>(p_token.data()),
               p_token.size(),
               message,
               labelLen + c_nonceSize * 2,
               p_outProof);
}

inline void ComputeClientAuthProof(const std::string& p_token,
                                   const std::uint8_t p_serverNonce[c_nonceSize],
                                   const std::uint8_t p_clientNonce[c_nonceSize],
                                   std::uint8_t p_outProof[c_digestSize])
{
    ComputeHandshakeProof(p_token, "SPTAG-CLIENT-AUTH-v1", p_serverNonce, p_clientNonce, p_outProof);
}

inline void ComputeServerAuthProof(const std::string& p_token,
                                   const std::uint8_t p_serverNonce[c_nonceSize],
                                   const std::uint8_t p_clientNonce[c_nonceSize],
                                   std::uint8_t p_outProof[c_digestSize])
{
    ComputeHandshakeProof(p_token, "SPTAG-SERVER-AUTH-v1", p_serverNonce, p_clientNonce, p_outProof);
}

} // namespace Auth
} // namespace Socket
} // namespace SPTAG

#endif // _SPTAG_SOCKET_AUTH_H_

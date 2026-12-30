// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "inc/Test.h"

#include "inc/Aggregator/AggregatorContext.h"
#include "inc/Aggregator/AggregatorService.h"
#include "inc/Client/ClientWrapper.h"
#include "inc/Client/Options.h"
#include "inc/Core/MetadataSet.h"
#include "inc/Core/VectorIndex.h"
#include "inc/Core/VectorSet.h"
#include "inc/Server/SearchService.h"
#include "inc/Server/ServiceContext.h"
#include "inc/Socket/Auth.h"
#include "inc/Socket/Packet.h"
#include "inc/Socket/RemoteSearchQuery.h"
#include "inc/Socket/Server.h"
#include "inc/Socket/SimpleSerialization.h"

#include <boost/asio.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace
{

struct ScopedTempDir
{
    std::filesystem::path m_path;

    explicit ScopedTempDir(const std::string &p_prefix)
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        m_path = std::filesystem::temp_directory_path() / (p_prefix + "_" + std::to_string(stamp));
        std::filesystem::create_directories(m_path);
    }

    ~ScopedTempDir()
    {
        std::error_code ec;
        std::filesystem::remove_all(m_path, ec);
    }
};

std::string BytesToHex(const std::uint8_t *p_data, std::size_t p_len)
{
    static const char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(p_len * 2);
    for (std::size_t i = 0; i < p_len; ++i)
    {
        out.push_back(kHex[(p_data[i] >> 4) & 0x0f]);
        out.push_back(kHex[p_data[i] & 0x0f]);
    }
    return out;
}

std::uint16_t ReserveEphemeralLoopbackPort()
{
    boost::asio::io_context io;
    boost::asio::ip::tcp::acceptor acceptor(
        io, boost::asio::ip::tcp::endpoint(boost::asio::ip::make_address("127.0.0.1"), 0));
    const std::uint16_t port = acceptor.local_endpoint().port();
    acceptor.close();
    return port;
}

bool PerformRawClientHandshake(boost::asio::ip::tcp::socket &p_socket, const std::string &p_token)
{
    using namespace SPTAG::Socket;

    boost::system::error_code ec;
    std::uint8_t headerBuf[PacketHeader::c_bufferSize];
    boost::asio::read(p_socket, boost::asio::buffer(headerBuf, sizeof(headerBuf)), ec);
    if (ec)
    {
        return false;
    }

    PacketHeader challengeHdr;
    if (!challengeHdr.ReadBuffer(headerBuf, sizeof(headerBuf)) ||
        PacketType::AuthChallenge != challengeHdr.m_packetType ||
        Auth::c_authChallengeBodySize != challengeHdr.m_bodyLength)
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
    Auth::ComputeClientAuthProof(p_token, serverNonce, clientNonce, clientProof);

    Packet req;
    req.Header().m_packetType = PacketType::AuthRequest;
    req.Header().m_processStatus = PacketProcessStatus::Ok;
    req.Header().m_bodyLength = Auth::c_authRequestBodySize;
    BOOST_REQUIRE(req.AllocateBuffer(Auth::c_authRequestBodySize));
    std::memcpy(req.Body(), clientNonce, Auth::c_nonceSize);
    std::memcpy(req.Body() + Auth::c_nonceSize, clientProof, Auth::c_digestSize);
    req.Header().WriteBuffer(req.HeaderBuffer());

    boost::asio::write(p_socket, boost::asio::buffer(req.Buffer(), req.BufferLength()), ec);
    if (ec)
    {
        return false;
    }

    boost::asio::read(p_socket, boost::asio::buffer(headerBuf, sizeof(headerBuf)), ec);
    if (ec)
    {
        return false;
    }

    PacketHeader respHdr;
    if (!respHdr.ReadBuffer(headerBuf, sizeof(headerBuf)) ||
        PacketType::AuthResponse != respHdr.m_packetType ||
        PacketProcessStatus::Ok != respHdr.m_processStatus ||
        Auth::c_authResponseBodySize != respHdr.m_bodyLength)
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
    Auth::ComputeServerAuthProof(p_token, serverNonce, clientNonce, expectedServerProof);
    if (!Auth::ConstantTimeEqual(serverProof, expectedServerProof, Auth::c_digestSize))
    {
        return false;
    }

    // Drain the initial RegisterRequest sent by server right after authentication.
    boost::asio::read(p_socket, boost::asio::buffer(headerBuf, sizeof(headerBuf)), ec);
    return !ec;
}

bool ExpectSocketClosedSoon(boost::asio::ip::tcp::socket &p_socket)
{
#ifdef _WIN32
    DWORD timeout = 2000;
    ::setsockopt(p_socket.native_handle(), SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&timeout),
                 sizeof(timeout));
#else
    struct timeval tv;
    tv.tv_sec = 2;
    tv.tv_usec = 0;
    ::setsockopt(p_socket.native_handle(), SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif

    std::uint8_t byte = 0;
    boost::system::error_code ec;
    const std::size_t n = p_socket.read_some(boost::asio::buffer(&byte, 1), ec);
    return (0 == n) || bool(ec);
}

void BuildTinyIndex(const std::filesystem::path &p_indexDir)
{
    constexpr SPTAG::SizeType numVectors = 8;
    constexpr SPTAG::DimensionType dim = 4;

    std::vector<float> rawVecs(numVectors * dim);
    std::string allMeta;
    std::vector<std::uint64_t> metaOffsets;
    metaOffsets.push_back(0);

    for (SPTAG::SizeType i = 0; i < numVectors; ++i)
    {
        for (SPTAG::DimensionType d = 0; d < dim; ++d)
        {
            rawVecs[i * dim + d] = static_cast<float>(i * 10 + d);
        }
        std::string label = "doc_" + std::to_string(i);
        allMeta += label;
        metaOffsets.push_back(static_cast<std::uint64_t>(allMeta.size()));
    }

    auto index = SPTAG::VectorIndex::CreateInstance(SPTAG::IndexAlgoType::BKT, SPTAG::VectorValueType::Float);
    index->SetParameter("DistCalcMethod", "L2");
    index->SetParameter("NumberOfThreads", "1");

    SPTAG::ByteArray vecBytes(reinterpret_cast<std::uint8_t *>(rawVecs.data()), rawVecs.size() * sizeof(float), false);
    std::shared_ptr<SPTAG::VectorSet> vecSet(
        new SPTAG::BasicVectorSet(vecBytes, SPTAG::VectorValueType::Float, dim, numVectors));

    SPTAG::ByteArray metaBytes(reinterpret_cast<std::uint8_t *>(&allMeta[0]), allMeta.size(), false);
    SPTAG::ByteArray metaIdxBytes(reinterpret_cast<std::uint8_t *>(metaOffsets.data()),
                                  metaOffsets.size() * sizeof(std::uint64_t), false);
    std::shared_ptr<SPTAG::MetadataSet> metaSet(new SPTAG::MemMetadataSet(metaBytes, metaIdxBytes, numVectors));

    BOOST_REQUIRE(SPTAG::ErrorCode::Success == index->BuildIndex(vecSet, metaSet, true));
    BOOST_REQUIRE(SPTAG::ErrorCode::Success == index->SaveIndex(p_indexDir.string()));
}

} // namespace

BOOST_AUTO_TEST_SUITE(SocketSecurityTest)

BOOST_AUTO_TEST_CASE(SimpleSerializationBoundsTest)
{
    using namespace SPTAG;
    using namespace SPTAG::Socket::SimpleSerialization;

    // Fundamental read bounds checks
    {
        std::uint32_t out = 0;
        std::uint8_t buf[4] = {1, 2, 3, 4};
        BOOST_CHECK(nullptr == SimpleReadBuffer(nullptr, buf + 4, out));
        BOOST_CHECK(nullptr == SimpleReadBuffer(buf, nullptr, out));
        BOOST_CHECK(nullptr == SimpleReadBuffer(buf + 4, buf, out));
        BOOST_CHECK(nullptr == SimpleReadBuffer(buf, buf + 3, out));
        BOOST_CHECK(buf + 4 == SimpleReadBuffer(buf, buf + 4, out));
    }

    // String read with truncated buffer and inconsistent length prefix
    {
        const std::string expected = "hello_sptag";
        std::vector<std::uint8_t> buf(EstimateBufferSize(expected));
        BOOST_CHECK(buf.data() + buf.size() == SimpleWriteBuffer(expected, buf.data()));

        std::string actual;
        BOOST_CHECK(nullptr == SimpleReadBuffer(buf.data(), buf.data() + 2, actual));
        BOOST_CHECK(nullptr == SimpleReadBuffer(buf.data(), buf.data() + buf.size() - 1, actual));
        BOOST_CHECK(buf.data() + buf.size() == SimpleReadBuffer(buf.data(), buf.data() + buf.size(), actual));
        BOOST_CHECK_EQUAL(expected, actual);

        // Inflate length field to exceed packet end and to 0xFFFFFFFF
        std::vector<std::uint8_t> badBuf(8, 0x41);
        const std::uint32_t inflatedLen = 4096;
        SimpleWriteBuffer(inflatedLen, badBuf.data());
        BOOST_CHECK(nullptr == SimpleReadBuffer(badBuf.data(), badBuf.data() + badBuf.size(), actual));
        BOOST_CHECK(actual.empty());

        const std::uint32_t maxLen = 0xFFFFFFFFu;
        SimpleWriteBuffer(maxLen, badBuf.data());
        BOOST_CHECK(nullptr == SimpleReadBuffer(badBuf.data(), badBuf.data() + badBuf.size(), actual));
    }

    // ByteArray read with truncated buffer and inconsistent length prefix
    {
        const char payload[] = "meta_payload";
        ByteArray src = ByteArray::Alloc(sizeof(payload) - 1);
        std::memcpy(src.Data(), payload, sizeof(payload) - 1);

        std::vector<std::uint8_t> buf(EstimateBufferSize(src));
        BOOST_CHECK(buf.data() + buf.size() == SimpleWriteBuffer(src, buf.data()));

        ByteArray dst;
        BOOST_CHECK(nullptr == SimpleReadBuffer(buf.data(), buf.data() + 3, dst));
        BOOST_CHECK(nullptr == SimpleReadBuffer(buf.data(), buf.data() + buf.size() - 1, dst));
        BOOST_CHECK(buf.data() + buf.size() == SimpleReadBuffer(buf.data(), buf.data() + buf.size(), dst));
        BOOST_CHECK_EQUAL(src.Length(), dst.Length());
        BOOST_CHECK_EQUAL(0, std::memcmp(src.Data(), dst.Data(), src.Length()));

        std::vector<std::uint8_t> badBuf(6, 0x5A);
        const std::uint32_t maxLen = 0xFFFFFFFFu;
        SimpleWriteBuffer(maxLen, badBuf.data());
        BOOST_CHECK(nullptr == SimpleReadBuffer(badBuf.data(), badBuf.data() + badBuf.size(), dst));
        BOOST_CHECK_EQUAL(0u, dst.Length());
    }

    // SharedPtr read with invalid bool byte and truncated payload
    {
        std::shared_ptr<std::uint32_t> val(new std::uint32_t(0x12345678u));
        std::uint8_t buf[5];
        BOOST_CHECK(buf + sizeof(buf) == SimpleWriteSharedPtrBuffer(val, buf));

        std::shared_ptr<std::uint32_t> out;
        BOOST_CHECK(nullptr == SimpleReadSharedPtrBuffer(buf, buf + 3, out));
        BOOST_CHECK(nullptr == out);
        BOOST_CHECK(buf + sizeof(buf) == SimpleReadSharedPtrBuffer(buf, buf + sizeof(buf), out));
        BOOST_REQUIRE(nullptr != out);
        BOOST_CHECK_EQUAL(0x12345678u, *out);

        // Invalid boolean tag (2)
        buf[0] = 2;
        BOOST_CHECK(nullptr == SimpleReadSharedPtrBuffer(buf, buf + sizeof(buf), out));
        BOOST_CHECK(nullptr == out);
    }
}

BOOST_AUTO_TEST_CASE(PacketOverflowAndHeaderBoundsTest)
{
    using namespace SPTAG::Socket;

    Packet uninitPacket;
    BOOST_CHECK_EQUAL(0u, uninitPacket.BufferCapacity());
    BOOST_CHECK_EQUAL(0u, uninitPacket.BufferLength());
    BOOST_CHECK(nullptr == uninitPacket.Body());
    BOOST_CHECK(nullptr == uninitPacket.BodyEnd());

    // Integer overflow attempts around 2^32 - 16
    BOOST_CHECK(!uninitPacket.AllocateBuffer(0xFFFFFFFFu));
    BOOST_CHECK(!uninitPacket.AllocateBuffer(0xFFFFFFF8u));
    BOOST_CHECK(!uninitPacket.AllocateBuffer(Packet::c_maxBodyCapacity + 1));
    BOOST_CHECK_EQUAL(0u, uninitPacket.BufferCapacity());
    BOOST_CHECK(nullptr == uninitPacket.Body());

    // Valid allocation
    BOOST_REQUIRE(uninitPacket.AllocateBuffer(32));
    uninitPacket.Header().m_bodyLength = 32;
    BOOST_CHECK_EQUAL(static_cast<std::uint32_t>(PacketHeader::c_bufferSize + 32), uninitPacket.BufferCapacity());
    BOOST_CHECK_EQUAL(static_cast<std::uint32_t>(PacketHeader::c_bufferSize + 32), uninitPacket.BufferLength());
    BOOST_CHECK_EQUAL(uninitPacket.Body() + 32, uninitPacket.BodyEnd());

    // Header inconsistent with allocated capacity must return null BodyEnd / 0 BufferLength
    uninitPacket.Header().m_bodyLength = 64;
    BOOST_CHECK(nullptr == uninitPacket.BodyEnd());
    BOOST_CHECK_EQUAL(0u, uninitPacket.BufferLength());

    // PacketHeader::ReadBuffer rejects short buffers
    PacketHeader hdr;
    std::uint8_t shortHdr[PacketHeader::c_bufferSize - 1] = {};
    BOOST_CHECK(!hdr.ReadBuffer(nullptr, PacketHeader::c_bufferSize));
    BOOST_CHECK(!hdr.ReadBuffer(shortHdr, sizeof(shortHdr)));
}

BOOST_AUTO_TEST_CASE(RemoteQueryDeserializationBoundsTest)
{
    using namespace SPTAG::Socket;

    RemoteQuery query;
    query.m_queryString = "1.0|2.0|3.0|4.0 $resultnum:3";

    std::vector<std::uint8_t> buf(query.EstimateBufferSize());
    BOOST_REQUIRE(buf.data() + buf.size() == query.Write(buf.data()));

    // Truncation at every byte offset strictly less than full size must fail safely
    for (std::size_t cut = 0; cut < buf.size(); ++cut)
    {
        RemoteQuery parsed;
        BOOST_CHECK(nullptr == parsed.Read(buf.data(), buf.data() + cut));
    }

    // Valid exact read
    {
        RemoteQuery parsed;
        BOOST_CHECK(buf.data() + buf.size() == parsed.Read(buf.data(), buf.data() + buf.size()));
        BOOST_CHECK_EQUAL(query.m_queryString, parsed.m_queryString);
    }

    // Configured max query length limit
    {
        RemoteQuery parsed;
        BOOST_CHECK(nullptr == parsed.Read(buf.data(), buf.data() + buf.size(), 4));
    }

    // Inconsistent string length field (claims 10000 bytes in a 16-byte packet)
    {
        std::vector<std::uint8_t> malformed = buf;
        const std::uint32_t fakeLen = 10000;
        SimpleSerialization::SimpleWriteBuffer(fakeLen, malformed.data() + 5);
        RemoteQuery parsed;
        BOOST_CHECK(nullptr == parsed.Read(malformed.data(), malformed.data() + malformed.size()));
        BOOST_CHECK(parsed.m_queryString.empty());
    }

    // Invalid QueryType enum value
    {
        std::vector<std::uint8_t> malformed = buf;
        malformed[4] = 0x7f;
        RemoteQuery parsed;
        BOOST_CHECK(nullptr == parsed.Read(malformed.data(), malformed.data() + malformed.size()));
    }
}

BOOST_AUTO_TEST_CASE(RemoteSearchResultDeserializationBoundsTest)
{
    using namespace SPTAG;
    using namespace SPTAG::Socket;

    RemoteSearchResult src;
    src.m_status = RemoteSearchResult::ResultStatus::Success;
    src.m_allIndexResults.resize(1);
    src.m_allIndexResults[0].m_indexName = "idx_a";
    src.m_allIndexResults[0].m_results.Init(nullptr, 2, true);
    src.m_allIndexResults[0].m_results.SetResult(0, 7, 1.25f);
    src.m_allIndexResults[0].m_results.SetResult(1, 9, 2.5f);

    ByteArray meta0 = ByteArray::Alloc(4);
    std::memcpy(meta0.Data(), "m000", 4);
    ByteArray meta1 = ByteArray::Alloc(5);
    std::memcpy(meta1.Data(), "m1111", 5);
    src.m_allIndexResults[0].m_results.SetMetadata(0, std::move(meta0));
    src.m_allIndexResults[0].m_results.SetMetadata(1, std::move(meta1));

    std::vector<std::uint8_t> validBuf(src.EstimateBufferSize());
    BOOST_REQUIRE(validBuf.data() + validBuf.size() == src.Write(validBuf.data()));

    // Every truncated prefix must be rejected without crash or partial results
    for (std::size_t cut = 0; cut < validBuf.size(); ++cut)
    {
        RemoteSearchResult dst;
        BOOST_CHECK(nullptr == dst.Read(validBuf.data(), validBuf.data() + cut));
        BOOST_CHECK(dst.m_allIndexResults.empty());
    }

    // Exact valid buffer succeeds
    {
        RemoteSearchResult dst;
        BOOST_REQUIRE(validBuf.data() + validBuf.size() == dst.Read(validBuf.data(), validBuf.data() + validBuf.size()));
        BOOST_CHECK(RemoteSearchResult::ResultStatus::Success == dst.m_status);
        BOOST_REQUIRE_EQUAL(1u, dst.m_allIndexResults.size());
        BOOST_CHECK_EQUAL("idx_a", dst.m_allIndexResults[0].m_indexName);
        BOOST_REQUIRE_EQUAL(2, dst.m_allIndexResults[0].m_results.GetResultNum());
        BOOST_CHECK_EQUAL(7, dst.m_allIndexResults[0].m_results.GetResult(0)->VID);
        BOOST_CHECK_EQUAL(4u, dst.m_allIndexResults[0].m_results.GetMetadata(0).Length());
        BOOST_CHECK_EQUAL(5u, dst.m_allIndexResults[0].m_results.GetMetadata(1).Length());
    }

    // Unbounded index count (0xFFFFFFFF) in small packet rejected before resize()
    {
        std::vector<std::uint8_t> bad = validBuf;
        const std::uint32_t hugeIndexCount = 0xFFFFFFFFu;
        SimpleSerialization::SimpleWriteBuffer(hugeIndexCount, bad.data() + 5);
        RemoteSearchResult dst;
        BOOST_CHECK(nullptr == dst.Read(bad.data(), bad.data() + bad.size()));
        BOOST_CHECK(dst.m_allIndexResults.empty());
    }

    // Configured maxIndexCount / maxResultCount caps enforced
    {
        RemoteSearchResult dst;
        BOOST_CHECK(nullptr == dst.Read(validBuf.data(), validBuf.data() + validBuf.size(), /*maxIndexCount=*/0, 10));
        BOOST_CHECK(nullptr == dst.Read(validBuf.data(), validBuf.data() + validBuf.size(), 10, /*maxResultCount=*/1));
    }

    // Unbounded resNum (0xFFFFFFFF and 0x80000000) in small packet rejected before Init()
    {
        const std::size_t resNumOffset = 2 + 2 + 1 + 4 + (4 + 5); // header + indexCount + "idx_a"
        for (std::uint32_t badResNum : {0xFFFFFFFFu, 0x80000000u, 1000u})
        {
            std::vector<std::uint8_t> bad = validBuf;
            SimpleSerialization::SimpleWriteBuffer(badResNum, bad.data() + resNumOffset);
            RemoteSearchResult dst;
            BOOST_CHECK(nullptr == dst.Read(bad.data(), bad.data() + bad.size()));
            BOOST_CHECK(dst.m_allIndexResults.empty());
        }
    }

    // Inflated metadata ByteArray length rejected safely
    {
        const std::size_t meta0LenOffset = 2 + 2 + 1 + 4 + (4 + 5) + 4 + 1 + 2 * (4 + 4);
        std::vector<std::uint8_t> bad = validBuf;
        const std::uint32_t fakeMetaLen = 8192;
        SimpleSerialization::SimpleWriteBuffer(fakeMetaLen, bad.data() + meta0LenOffset);
        RemoteSearchResult dst;
        BOOST_CHECK(nullptr == dst.Read(bad.data(), bad.data() + bad.size()));
        BOOST_CHECK(dst.m_allIndexResults.empty());
    }
}

BOOST_AUTO_TEST_CASE(Sha256AndHmacRfcVectorsTest)
{
    using namespace SPTAG::Socket::Auth;

    std::uint8_t digest[c_digestSize];
    const char *abc = "abc";
    Sha256::Compute(reinterpret_cast<const std::uint8_t *>(abc), 3, digest);
    BOOST_CHECK_EQUAL("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                      BytesToHex(digest, sizeof(digest)));

    // RFC 4231 Test Case 2
    const std::string key2 = "Jefe";
    const std::string data2 = "what do ya want for nothing?";
    HmacSha256(reinterpret_cast<const std::uint8_t *>(key2.data()), key2.size(),
               reinterpret_cast<const std::uint8_t *>(data2.data()), data2.size(), digest);
    BOOST_CHECK_EQUAL("5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843",
                      BytesToHex(digest, sizeof(digest)));

    // RFC 4231 Test Case 6 (131-byte key > 64-byte block size)
    std::vector<std::uint8_t> key6(131, 0xaau);
    const std::string data6 = "Test Using Larger Than Block-Size Key - Hash Key First";
    HmacSha256(key6.data(), key6.size(), reinterpret_cast<const std::uint8_t *>(data6.data()), data6.size(), digest);
    BOOST_CHECK_EQUAL("60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54",
                      BytesToHex(digest, sizeof(digest)));
}

BOOST_AUTO_TEST_CASE(LoopbackDefaultsAndAuthRequirementTest)
{
    ScopedTempDir tempDir("sptag_cfg_test");
    const auto serverIni = tempDir.m_path / "server_no_auth.ini";
    {
        std::ofstream out(serverIni);
        out << "[Service]\n"
            << "ListenPort=0\n"
            << "[QueryConfig]\n"
            << "DefaultMaxResultNumber=4\n";
    }

    SPTAG::Service::ServiceContext svcCtx(serverIni.string());
    BOOST_REQUIRE(svcCtx.IsInitialized());
    BOOST_CHECK_EQUAL("127.0.0.1", svcCtx.GetServiceSettings()->m_listenAddr);
    BOOST_CHECK(!svcCtx.GetServiceSettings()->m_allowUnauthenticated);

    // SearchService in socket mode must refuse startup without AuthToken
    {
        SPTAG::Service::SearchService svc;
        std::string arg0 = "Server";
        std::string arg1 = "-m";
        std::string arg2 = "socket";
        std::string arg3 = "-c";
        std::string arg4 = serverIni.string();
        char *argv[] = {&arg0[0], &arg1[0], &arg2[0], &arg3[0], &arg4[0]};
        BOOST_CHECK(!svc.Initialize(5, argv));
    }

    // AggregatorContext defaults to 127.0.0.1 and refuses startup without AuthToken
    const auto aggNoAuthIni = tempDir.m_path / "agg_no_auth.ini";
    {
        std::ofstream out(aggNoAuthIni);
        out << "[Service]\n"
            << "ListenPort=0\n";
    }
    {
        SPTAG::Aggregator::AggregatorService agg;
        BOOST_CHECK(!agg.Initialize(aggNoAuthIni.string()));
    }

    const auto aggWithAuthIni = tempDir.m_path / "agg_with_auth.ini";
    {
        std::ofstream out(aggWithAuthIni);
        out << "[Service]\n"
            << "ListenPort=0\n"
            << "AuthToken=test-secret\n";
    }
    {
        SPTAG::Aggregator::AggregatorContext aggCtx(aggWithAuthIni.string());
        BOOST_REQUIRE(aggCtx.IsInitialized());
        BOOST_CHECK_EQUAL("127.0.0.1", aggCtx.GetSettings()->m_listenAddr);
    }

    // Socket::Server directly refuses empty AuthToken when p_allowUnauthenticated is false
    SPTAG::Socket::PacketHandlerMapPtr handlers(new SPTAG::Socket::PacketHandlerMap);
    BOOST_CHECK_THROW(SPTAG::Socket::Server("127.0.0.1", "0", handlers, 1, "", false), std::runtime_error);
}

BOOST_AUTO_TEST_CASE(EndToEndAuthAndMalformedPacketRejectionTest)
{
    using namespace SPTAG;
    using namespace SPTAG::Socket;

    ScopedTempDir tempDir("sptag_e2e_sec");
    const auto indexDir = tempDir.m_path / "bkt_idx";
    BuildTinyIndex(indexDir);

    const std::string backendSecret = "backend-shared-secret-key";
    const std::string clientSecret = "client-shared-secret-key";

    const auto serverIni = tempDir.m_path / "server.ini";
    {
        std::ofstream out(serverIni);
        out << "[Service]\n"
            << "ListenAddr=127.0.0.1\n"
            << "ListenPort=0\n"
            << "ThreadNumber=2\n"
            << "SocketThreadNumber=2\n"
            << "AuthToken=" << backendSecret << "\n"
            << "MaxPacketBodySize=4096\n"
            << "[QueryConfig]\n"
            << "DefaultMaxResultNumber=3\n"
            << "MaxResultNumber=16\n"
            << "DefaultSeparator=|\n"
            << "[Index]\n"
            << "List=BKT\n"
            << "[Index_BKT]\n"
            << "IndexFolder=" << indexDir.string() << "\n";
    }

    Service::SearchService searchService;
    {
        std::string a0 = "Server", a1 = "-m", a2 = "socket", a3 = "-c", a4 = serverIni.string();
        char *argv[] = {&a0[0], &a1[0], &a2[0], &a3[0], &a4[0]};
        BOOST_REQUIRE(searchService.Initialize(5, argv));
    }

    std::thread serverThread([&searchService]() { searchService.Run(); });
    std::uint16_t serverPort = 0;
    for (int i = 0; i < 200 && 0 == serverPort; ++i)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        serverPort = searchService.GetListenPort();
    }
    BOOST_REQUIRE(serverPort != 0);

    const auto aggIni = tempDir.m_path / "aggregator.ini";
    {
        std::ofstream out(aggIni);
        out << "[Service]\n"
            << "ListenAddr=127.0.0.1\n"
            << "ListenPort=0\n"
            << "ThreadNumber=2\n"
            << "SocketThreadNumber=2\n"
            << "SearchTimeout=2000\n"
            << "AuthToken=" << clientSecret << "\n"
            << "BackendAuthToken=" << backendSecret << "\n"
            << "MaxPacketBodySize=4096\n"
            << "[Servers]\n"
            << "Number=1\n"
            << "[Server_0]\n"
            << "Address=127.0.0.1\n"
            << "Port=" << serverPort << "\n";
    }

    Aggregator::AggregatorService aggregatorService;
    BOOST_REQUIRE(aggregatorService.Initialize(aggIni.string()));
    std::thread aggThread([&aggregatorService]() { aggregatorService.Run(); });

    std::uint16_t aggPort = 0;
    for (int i = 0; i < 200 && 0 == aggPort; ++i)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        aggPort = aggregatorService.GetListenPort();
    }
    BOOST_REQUIRE(aggPort != 0);

    // Wait briefly for Aggregator -> SearchService authenticated connection to establish
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    // 1. Unauthenticated raw TCP client sending malformed SearchRequest to Server & Aggregator is rejected immediately
    for (std::uint16_t targetPort : {serverPort, aggPort})
    {
        boost::asio::io_context io;
        boost::asio::ip::tcp::socket rawSock(io);
        rawSock.connect(boost::asio::ip::tcp::endpoint(boost::asio::ip::make_address("127.0.0.1"), targetPort));

        // Drain server's AuthChallenge then try sending SearchRequest without authenticating
        std::uint8_t challengeBytes[PacketHeader::c_bufferSize + Auth::c_authChallengeBodySize];
        boost::system::error_code ec;
        boost::asio::read(rawSock, boost::asio::buffer(challengeBytes, sizeof(challengeBytes)), ec);
        BOOST_REQUIRE(!ec);

        Packet unauthSearch;
        unauthSearch.Header().m_packetType = PacketType::SearchRequest;
        unauthSearch.Header().m_processStatus = PacketProcessStatus::Ok;
        unauthSearch.Header().m_bodyLength = 12;
        BOOST_REQUIRE(unauthSearch.AllocateBuffer(12));
        std::memset(unauthSearch.Body(), 0xFF, 12);
        unauthSearch.Header().WriteBuffer(unauthSearch.HeaderBuffer());

        boost::asio::write(rawSock, boost::asio::buffer(unauthSearch.Buffer(), unauthSearch.BufferLength()), ec);
        BOOST_CHECK(ExpectSocketClosedSoon(rawSock));
    }

    // 2. ClientWrapper with empty or wrong token fails to authenticate
    {
        SPTAG::Client::ClientOptions emptyAuthOpts;
        emptyAuthOpts.m_serverAddr = "127.0.0.1";
        emptyAuthOpts.m_serverPort = std::to_string(aggPort);
        SPTAG::Client::ClientWrapper emptyAuthClient(emptyAuthOpts);
        BOOST_CHECK(!emptyAuthClient.IsAvailable());

        SPTAG::Client::ClientOptions badOpts;
        badOpts.m_serverAddr = "127.0.0.1";
        badOpts.m_serverPort = std::to_string(aggPort);
        badOpts.m_authToken = "wrong-token";
        SPTAG::Client::ClientWrapper badClient(badOpts);
        BOOST_CHECK(!badClient.IsAvailable());
    }

    // 3. Authenticated raw client sending oversized header / inflated string length / trailing garbage is rejected safely
    const std::pair<std::uint16_t, std::string> targets[] = {
        {serverPort, backendSecret},
        {aggPort, clientSecret}
    };
    for (const auto &target : targets)
    {
        // 3a. Header bodyLength exceeding MaxPacketBodySize (4096)
        {
            boost::asio::io_context io;
            boost::asio::ip::tcp::socket sock(io);
            sock.connect(boost::asio::ip::tcp::endpoint(boost::asio::ip::make_address("127.0.0.1"), target.first));
            BOOST_REQUIRE(PerformRawClientHandshake(sock, target.second));

            PacketHeader hugeHdr;
            hugeHdr.m_packetType = PacketType::SearchRequest;
            hugeHdr.m_processStatus = PacketProcessStatus::Ok;
            hugeHdr.m_bodyLength = 1024 * 1024;
            std::uint8_t hdrBytes[PacketHeader::c_bufferSize];
            hugeHdr.WriteBuffer(hdrBytes);

            boost::system::error_code ec;
            boost::asio::write(sock, boost::asio::buffer(hdrBytes, sizeof(hdrBytes)), ec);
            BOOST_CHECK(ExpectSocketClosedSoon(sock));
        }

        // 3b. Inflated query string length inside small body (12-byte body claiming 2048-byte string)
        {
            boost::asio::io_context io;
            boost::asio::ip::tcp::socket sock(io);
            sock.connect(boost::asio::ip::tcp::endpoint(boost::asio::ip::make_address("127.0.0.1"), target.first));
            BOOST_REQUIRE(PerformRawClientHandshake(sock, target.second));

            Packet badQueryPkt;
            badQueryPkt.Header().m_packetType = PacketType::SearchRequest;
            badQueryPkt.Header().m_processStatus = PacketProcessStatus::Ok;
            badQueryPkt.Header().m_bodyLength = 12;
            badQueryPkt.Header().m_resourceID = 42;
            BOOST_REQUIRE(badQueryPkt.AllocateBuffer(12));
            std::uint8_t *p = badQueryPkt.Body();
            p = SimpleSerialization::SimpleWriteBuffer(RemoteQuery::MajorVersion(), p);
            p = SimpleSerialization::SimpleWriteBuffer(RemoteQuery::MirrorVersion(), p);
            p = SimpleSerialization::SimpleWriteBuffer(RemoteQuery::QueryType::String, p);
            p = SimpleSerialization::SimpleWriteBuffer(static_cast<std::uint32_t>(2048), p);
            std::memset(p, 'A', 3);
            badQueryPkt.Header().WriteBuffer(badQueryPkt.HeaderBuffer());

            boost::system::error_code ec;
            boost::asio::write(sock, boost::asio::buffer(badQueryPkt.Buffer(), badQueryPkt.BufferLength()), ec);
            BOOST_CHECK(ExpectSocketClosedSoon(sock));
        }

        // 3c. Inconsistent packet bodyLength larger than serialized RemoteQuery (trailing bytes)
        {
            boost::asio::io_context io;
            boost::asio::ip::tcp::socket sock(io);
            sock.connect(boost::asio::ip::tcp::endpoint(boost::asio::ip::make_address("127.0.0.1"), target.first));
            BOOST_REQUIRE(PerformRawClientHandshake(sock, target.second));

            RemoteQuery validQuery;
            validQuery.m_queryString = "0|1|2|3";
            const std::uint32_t extraBodyLen = static_cast<std::uint32_t>(validQuery.EstimateBufferSize() + 8);

            Packet trailingPkt;
            trailingPkt.Header().m_packetType = PacketType::SearchRequest;
            trailingPkt.Header().m_processStatus = PacketProcessStatus::Ok;
            trailingPkt.Header().m_bodyLength = extraBodyLen;
            trailingPkt.Header().m_resourceID = 43;
            BOOST_REQUIRE(trailingPkt.AllocateBuffer(extraBodyLen));
            std::memset(trailingPkt.Body(), 0xCC, extraBodyLen);
            validQuery.Write(trailingPkt.Body());
            trailingPkt.Header().WriteBuffer(trailingPkt.HeaderBuffer());

            boost::system::error_code ec;
            boost::asio::write(sock, boost::asio::buffer(trailingPkt.Buffer(), trailingPkt.BufferLength()), ec);
            BOOST_CHECK(ExpectSocketClosedSoon(sock));
        }
    }

    // 4. Valid authenticated end-to-end search through ClientWrapper -> AggregatorService -> SearchService succeeds
    {
        SPTAG::Client::ClientOptions validOpts;
        validOpts.m_serverAddr = "127.0.0.1";
        validOpts.m_serverPort = std::to_string(aggPort);
        validOpts.m_authToken = clientSecret;
        validOpts.m_searchTimeout = 5000;

        SPTAG::Client::ClientWrapper client(validOpts);
        BOOST_REQUIRE(client.IsAvailable());

        RemoteQuery query;
        query.m_queryString = "0|1|2|3 $resultnum:2 $extractmetadata:true";

        RemoteSearchResult searchRes;
        client.SendQueryAsync(query, [&searchRes](RemoteSearchResult p_res) { searchRes = std::move(p_res); },
                              validOpts);
        client.WaitAllFinished();

        BOOST_CHECK(RemoteSearchResult::ResultStatus::Success == searchRes.m_status);
        BOOST_REQUIRE_EQUAL(1u, searchRes.m_allIndexResults.size());
        BOOST_REQUIRE_EQUAL(2, searchRes.m_allIndexResults[0].m_results.GetResultNum());
        BOOST_CHECK_EQUAL(0, searchRes.m_allIndexResults[0].m_results.GetResult(0)->VID);
        const auto &meta0 = searchRes.m_allIndexResults[0].m_results.GetMetadata(0);
        BOOST_CHECK_EQUAL("doc_0", std::string(reinterpret_cast<const char *>(meta0.Data()), meta0.Length()));
    }

    // 5. Aggregator TopK > 0 center-routing mode rejects malformed/mismatched queries and routes valid ones
    {
        const auto centersFile = tempDir.m_path / "centers.bin";
        {
            std::ofstream out(centersFile, std::ios::binary);
            const SizeType rows = 1;
            const DimensionType cols = 4;
            const float centerVec[4] = {0.0f, 1.0f, 2.0f, 3.0f};
            out.write(reinterpret_cast<const char *>(&rows), sizeof(rows));
            out.write(reinterpret_cast<const char *>(&cols), sizeof(cols));
            out.write(reinterpret_cast<const char *>(centerVec), sizeof(centerVec));
        }

        const auto topKAggIni = tempDir.m_path / "aggregator_topk.ini";
        {
            std::ofstream out(topKAggIni);
            out << "[Service]\n"
                << "ListenAddr=127.0.0.1\n"
                << "ListenPort=0\n"
                << "ThreadNumber=2\n"
                << "SocketThreadNumber=2\n"
                << "SearchTimeout=2000\n"
                << "TopK=1\n"
                << "Centers=" << centersFile.string() << "\n"
                << "ValueType=Float\n"
                << "DistCalcMethod=L2\n"
                << "AuthToken=" << clientSecret << "\n"
                << "BackendAuthToken=" << backendSecret << "\n"
                << "[Servers]\n"
                << "Number=1\n"
                << "[Server_0]\n"
                << "Address=127.0.0.1\n"
                << "Port=" << serverPort << "\n";
        }

        Aggregator::AggregatorService topKAgg;
        BOOST_REQUIRE(topKAgg.Initialize(topKAggIni.string()));
        std::thread topKThread([&topKAgg]() { topKAgg.Run(); });

        std::uint16_t topKPort = 0;
        for (int i = 0; i < 200 && 0 == topKPort; ++i)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            topKPort = topKAgg.GetListenPort();
        }
        BOOST_REQUIRE(topKPort != 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));

        SPTAG::Client::ClientOptions opts;
        opts.m_serverAddr = "127.0.0.1";
        opts.m_serverPort = std::to_string(topKPort);
        opts.m_authToken = clientSecret;
        opts.m_searchTimeout = 3000;

        SPTAG::Client::ClientWrapper topKClient(opts);
        BOOST_REQUIRE(topKClient.IsAvailable());

        // Dimension mismatch against 4-dim center fails cleanly instead of reading OOB in ComputeDistance
        RemoteQuery mismatchQuery;
        mismatchQuery.m_queryString = "1.0|2.0";
        RemoteSearchResult mismatchRes;
        topKClient.SendQueryAsync(mismatchQuery, [&mismatchRes](RemoteSearchResult p_r) { mismatchRes = std::move(p_r); },
                                  opts);
        topKClient.WaitAllFinished();
        BOOST_CHECK(RemoteSearchResult::ResultStatus::FailedExecute == mismatchRes.m_status);

        // Valid 4-dim query routes to Server_0 and succeeds
        RemoteQuery validQuery;
        validQuery.m_queryString = "0|1|2|3 $resultnum:1";
        RemoteSearchResult validRes;
        topKClient.SendQueryAsync(validQuery, [&validRes](RemoteSearchResult p_r) { validRes = std::move(p_r); }, opts);
        topKClient.WaitAllFinished();
        BOOST_CHECK(RemoteSearchResult::ResultStatus::Success == validRes.m_status);
        BOOST_REQUIRE_EQUAL(1u, validRes.m_allIndexResults.size());

        topKAgg.Stop();
        topKThread.join();
    }

    aggregatorService.Stop();
    searchService.Stop();
    aggThread.join();
    serverThread.join();
}

BOOST_AUTO_TEST_CASE(MalformedBackendResponseRejectedByAggregatorAndClientTest)
{
    using namespace SPTAG;
    using namespace SPTAG::Socket;

    ScopedTempDir tempDir("sptag_bad_backend");
    const std::string backendSecret = "backend-mock-secret";
    const std::string clientSecret = "client-agg-secret";

    // Start a mock backend server that replies with a malformed SearchResponse (inflated indexName length)
    std::shared_ptr<Server> mockBackend;
    PacketHandlerMapPtr backendHandlers(new PacketHandlerMap);
    backendHandlers->emplace(PacketType::SearchRequest, [&mockBackend](ConnectionID p_cid, Packet p_req) {
        Packet badResp;
        badResp.Header().m_packetType = PacketType::SearchResponse;
        badResp.Header().m_processStatus = PacketProcessStatus::Ok;
        badResp.Header().m_connectionID = p_req.Header().m_connectionID;
        badResp.Header().m_resourceID = p_req.Header().m_resourceID;
        badResp.Header().m_bodyLength = 15;
        if (!badResp.AllocateBuffer(15))
        {
            return;
        }
        std::uint8_t *p = badResp.Body();
        p = SimpleSerialization::SimpleWriteBuffer(RemoteSearchResult::MajorVersion(), p);
        p = SimpleSerialization::SimpleWriteBuffer(RemoteSearchResult::MirrorVersion(), p);
        p = SimpleSerialization::SimpleWriteBuffer(RemoteSearchResult::ResultStatus::Success, p);
        p = SimpleSerialization::SimpleWriteBuffer(static_cast<std::uint32_t>(1), p); // 1 IndexSearchResult
        // Claim indexName is 4096 bytes when only 2 bytes remain in body!
        p = SimpleSerialization::SimpleWriteBuffer(static_cast<std::uint32_t>(4096), p);
        p[0] = 'X';
        p[1] = 'Y';
        badResp.Header().WriteBuffer(badResp.HeaderBuffer());

        if (nullptr != mockBackend)
        {
            mockBackend->SendPacket(p_cid, std::move(badResp), nullptr);
        }
    });

    mockBackend.reset(new Server("127.0.0.1", "0", backendHandlers, 2, backendSecret, false, 4096));
    const std::uint16_t backendPort = mockBackend->GetListenPort();
    BOOST_REQUIRE(backendPort != 0);

    // 1. Direct ClientWrapper against malformed server rejects response with FailedExecute and empty results
    {
        SPTAG::Client::ClientOptions directOpts;
        directOpts.m_serverAddr = "127.0.0.1";
        directOpts.m_serverPort = std::to_string(backendPort);
        directOpts.m_authToken = backendSecret;
        directOpts.m_searchTimeout = 3000;

        SPTAG::Client::ClientWrapper directClient(directOpts);
        BOOST_REQUIRE(directClient.IsAvailable());

        RemoteQuery q;
        q.m_queryString = "0|1|2|3";
        RemoteSearchResult res;
        directClient.SendQueryAsync(q, [&res](RemoteSearchResult p_r) { res = std::move(p_r); }, directOpts);
        directClient.WaitAllFinished();

        BOOST_CHECK(RemoteSearchResult::ResultStatus::FailedExecute == res.m_status);
        BOOST_CHECK(res.m_allIndexResults.empty());
    }

    // 2. AggregatorService against malformed backend rejects backend response without copying/forwarding memory
    const auto aggIni = tempDir.m_path / "agg_bad_backend.ini";
    {
        std::ofstream out(aggIni);
        out << "[Service]\n"
            << "ListenAddr=127.0.0.1\n"
            << "ListenPort=0\n"
            << "ThreadNumber=2\n"
            << "SocketThreadNumber=2\n"
            << "SearchTimeout=2000\n"
            << "AuthToken=" << clientSecret << "\n"
            << "BackendAuthToken=" << backendSecret << "\n"
            << "[Servers]\n"
            << "Number=1\n"
            << "[Server_0]\n"
            << "Address=127.0.0.1\n"
            << "Port=" << backendPort << "\n";
    }

    Aggregator::AggregatorService agg;
    BOOST_REQUIRE(agg.Initialize(aggIni.string()));
    std::thread aggThread([&agg]() { agg.Run(); });

    std::uint16_t aggPort = 0;
    for (int i = 0; i < 200 && 0 == aggPort; ++i)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        aggPort = agg.GetListenPort();
    }
    BOOST_REQUIRE(aggPort != 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    {
        SPTAG::Client::ClientOptions clientOpts;
        clientOpts.m_serverAddr = "127.0.0.1";
        clientOpts.m_serverPort = std::to_string(aggPort);
        clientOpts.m_authToken = clientSecret;
        clientOpts.m_searchTimeout = 3000;

        SPTAG::Client::ClientWrapper client(clientOpts);
        BOOST_REQUIRE(client.IsAvailable());

        RemoteQuery q;
        q.m_queryString = "0|1|2|3";
        RemoteSearchResult res;
        client.SendQueryAsync(q, [&res](RemoteSearchResult p_r) { res = std::move(p_r); }, clientOpts);
        client.WaitAllFinished();

        BOOST_CHECK(res.m_allIndexResults.empty());
    }

    agg.Stop();
    aggThread.join();
    mockBackend.reset();
}

BOOST_AUTO_TEST_SUITE_END()

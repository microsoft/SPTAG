ARG BUILD_BASE=sptag-insert-build:mdx0cokv
ARG RUNTIME_BASE=sptag-twelve-final:f6d02
FROM ${BUILD_BASE} AS build
WORKDIR /src
COPY AnnService AnnService
COPY Test Test
COPY GPUSupport GPUSupport
COPY Wrappers Wrappers
COPY CMakeLists.txt .
RUN cmake -S . -B /membership-build -DCMAKE_BUILD_TYPE=Review -DCMAKE_CXX_FLAGS_REVIEW="-O1 -g0" \
    -DLIBRARYONLY=ON -DTIKV=ON -DROCKSDB=ON -DSPTAG_FAILURE_TESTS=ON && \
    cmake --build /membership-build --target SPTAGLibStatic -j3
COPY evaluation/failure_recovery_20261116/membership/probe.cpp Test/failure_recovery/MembershipProbe.cpp
RUN printf '%s\n' 'add_executable(MembershipProbe failure_recovery/MembershipProbe.cpp)' \
    'target_include_directories(MembershipProbe PRIVATE ${PROJECT_SOURCE_DIR}/AnnService ${PROJECT_SOURCE_DIR}/Test)' \
    'target_link_libraries(MembershipProbe SPTAGLibStatic ${Boost_LIBRARIES} ${TiKV_LIBRARIES})' >> Test/CMakeLists.txt && \
    cmake -S . -B /membership-build && \
    cmake --build /membership-build --target MembershipProbe -j3
FROM ${RUNTIME_BASE}
COPY --from=build /src/Review/MembershipProbe /runtime/MembershipProbe

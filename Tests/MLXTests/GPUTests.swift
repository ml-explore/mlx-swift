// Copyright © 2026 Apple Inc.

import MLX
import Testing

@Suite
struct GPUTests {

    @Test func aMetalBuildReportsMetalAndNotCUDA() {
        #expect(GPU.isMetalAvailable)
        #expect(!GPU.isCUDAAvailable)
    }
}

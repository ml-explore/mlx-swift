// Copyright © 2026 Apple Inc.

import MLX
import Testing

@Suite
struct GPUTests {

    @Test func aMetalBuildReportsMetalAndNotCUDA() {
        #expect(GPU.isMetalAvailable)
        #expect(!GPU.isCUDAAvailable)
    }

    @Test func devicesReportTheHardwareTheyRunOn() {
        #expect(Device.gpu.acceleratorType == .metal)
        #expect(Device.cpu.acceleratorType == .cpu)
        Device.withDefaultDevice(.cpu) {
            #expect(Device.defaultDevice().acceleratorType == .cpu)
        }
    }
}

// Copyright © 2026 Apple Inc.

import Foundation
import MLXNN
import Testing

@testable import MLX

extension EvalLockSuites {

    /// A compiled function runs on the default device and stream of each call.
    ///
    /// Part of ``EvalLockSuites`` because the tests take streams from the pool.
    @Suite(.serialized) struct CompileDeviceTests {}
}

extension EvalLockSuites.CompileDeviceTests {

    private static var x: MLXArray { MLXArray((0 ..< 4096).map { Float($0) / 512 - 4 }) }

    private class State: Updatable {
        var sum = MLXArray(Float(0))
        func innerState() -> [MLXArray] { [sum] }
    }

    private static func call(
        _ f: (MLXArray) -> MLXArray, on device: DeviceType
    ) -> [Float] {
        Device.withDefaultDevice(Device(device)) { f(x).asArray(Float.self) }
    }

    @Test(arguments: [[DeviceType.cpu, .gpu, .cpu, .gpu], [.gpu, .cpu, .gpu, .cpu]])
    func compiledFunctionFollowsTheDefaultDevice(order: [DeviceType]) {
        @Sendable func f(_ x: MLXArray) -> MLXArray { exp(sin(x) * 3) }

        nonisolated(unsafe) var traced: [DeviceType] = []
        let compiled = compile { (x: MLXArray) in
            traced.append(Device.defaultDevice().deviceType)
            return f(x)
        }
        for device in order {
            #expect(Self.call(compiled, on: device) == Self.call(f, on: device))
        }

        // one trace for the GPU, and a plain call each time on the CPU
        #expect(traced.filter { $0 == .gpu }.count == 1)
        #expect(traced.filter { $0 == .cpu }.count == 2)
    }

    /// The activations are compiled once per process and shared by all callers.
    @Test(arguments: [[DeviceType.cpu, .gpu, .cpu], [.gpu, .cpu, .gpu]])
    func geluFollowsTheDefaultDevice(order: [DeviceType]) {
        for device in order {
            let fresh = compile(shapeless: true) { (x: MLXArray) in
                x * (1 + erf(x / sqrt(2))) / 2
            }
            #expect(Self.call(gelu, on: device) == Self.call(fresh, on: device))
        }
    }

    @Test func stateIsUpdatedOnBothDevices() {
        let state = State()
        func f(_ x: MLXArray) -> MLXArray {
            state.sum = state.sum + x
            return state.sum * 2
        }
        let add = compile(inputs: [state], outputs: [state], f)

        var results: [Float] = []
        for device in [DeviceType.cpu, .gpu, .cpu] {
            Device.withDefaultDevice(Device(device)) {
                results.append(add(MLXArray(Float(1))).item())
            }
        }
        #expect(results == [2, 4, 6])
        #expect(state.sum.item(Float.self) == 3)
    }

    @Test func compiledFunctionFollowsTheDefaultStream() {
        nonisolated(unsafe) var traced: [Int] = []
        let compiled = compile { (x: MLXArray) in
            traced.append(MLX.Stream.defaultStream.index)
            return exp(x)
        }

        eval(compiled(Self.x))
        let outer = MLX.Stream.defaultStream.index
        #expect(traced == [outer])

        MLX.Stream.withNewDefaultStream {
            eval(compiled(Self.x))
            #expect(traced == [outer, MLX.Stream.defaultStream.index])
        }

        // streams are pooled, so later scopes reuse the stream and its trace
        for _ in 0 ..< 100 {
            MLX.Stream.withNewDefaultStream { eval(compiled(Self.x)) }
        }
        eval(compiled(Self.x))
        #expect(traced.count == 2)
    }
}

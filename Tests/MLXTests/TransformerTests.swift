// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

@testable import MLXNN

@Suite
struct TransformerTests {

    @Test(.randomSeed(42)) func decoderLayerPostNormCrossAttentionUsesResidualOutput() {
        let layer = TransformerDecoderLayer(dimensions: 8, numHeads: 2, normFirst: false)
        let x = normal([1, 3, 8])
        let memory = normal([1, 4, 8])
        let xMask = zeros([3, 3])
        let memoryMask = zeros([3, 4])

        let actual = layer(x, memory: memory, xMask: xMask, memoryMask: memoryMask)

        var expectedX = layer.ln1(x + layer.selfAttention(x, keys: x, values: x, mask: xMask))
        let crossOut = layer.crossAttention(
            expectedX, keys: memory, values: memory, mask: memoryMask)
        expectedX = layer.ln2(expectedX + crossOut)
        let mlpOut = layer.linear2(layer.activation(layer.linear1(expectedX)))
        let expected = layer.ln3(expectedX + mlpOut)

        expectEqual(actual, expected, rtol: 1e-5, atol: 1e-5)
    }

    @Test(.randomSeed(42)) func decoderLayerPreNormMatchesReference() {
        let layer = TransformerDecoderLayer(dimensions: 8, numHeads: 2, normFirst: true)
        let x = normal([1, 3, 8])
        let memory = normal([1, 4, 8])
        let xMask = zeros([3, 3])
        let memoryMask = zeros([3, 4])

        let actual = layer(x, memory: memory, xMask: xMask, memoryMask: memoryMask)

        var expectedX =
            x
            + layer.selfAttention(
                layer.ln1(x), keys: layer.ln1(x), values: layer.ln1(x), mask: xMask)
        let crossOut = layer.crossAttention(
            layer.ln2(expectedX), keys: memory, values: memory, mask: memoryMask)
        expectedX = expectedX + crossOut
        let mlpOut = layer.linear2(layer.activation(layer.linear1(layer.ln3(expectedX))))
        let expected = expectedX + mlpOut

        expectEqual(actual, expected, rtol: 1e-5, atol: 1e-5)
    }
}

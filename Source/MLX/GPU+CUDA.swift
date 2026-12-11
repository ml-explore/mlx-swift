// Copyright © 2024 Apple Inc.

import Cmlx
import Foundation

/// API for controlling GPU related features.
///
/// Note: previously this also had properties that managed the buffer use -- those are now
/// found in ``Memory`` but remain here as deprecated.
///
/// ### See Also
/// - <doc:running-on-ios>
/// - ``Memory``
public enum GPU {

    /// Whether MLX can run on a Metal device. Always `false` in a CUDA build.
    public static var isMetalAvailable: Bool {
        false
    }

    /// Whether MLX can run on a CUDA device.
    ///
    /// ``Device/gpu`` names the GPU of whichever backend MLX was built with, so code that runs
    /// a CUDA kernel should check this rather than the device type.
    public static var isCUDAAvailable: Bool {
        var available = false
        mlx_cuda_is_available(&available)
        return available
    }

    /// Returns GPU's recommended working set size in bytes as an `Int`.
    ///
    /// This value is derived from ``DeviceInfo/maxRecommendedWorkingSetSize`` and
    /// is clamped to `Int.max` when necessary. Returns `nil` when unavailable.
    public static func maxRecommendedWorkingSetBytes() -> Int? {
        return nil
    }
}

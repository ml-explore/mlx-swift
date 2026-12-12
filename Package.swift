// swift-tools-version: 6.3;(experimentalCGen)
// The swift-tools-version declares the minimum version of Swift required to build this package.
// Copyright © 2024 Apple Inc.

import PackageDescription

#if os(Linux)
    let cudaBuildPlugins: [Target.PluginUsage] = [
        .plugin(name: "CudaBuild")
    ]
    let cudaPackageDependencies: [Package.Dependency] = [
        .package(url: "https://github.com/apple/swift-argument-parser", from: "1.0.0")
    ]
    let cudaTargets: [Target] = [
        .executableTarget(
            name: "encuda",
            dependencies: [
                .product(name: "ArgumentParser", package: "swift-argument-parser")
            ],
            path: "Source/Encuda",
        ),
        .plugin(
            name: "CudaBuild",
            capability: .buildTool(),
            dependencies: [
                .target(name: "encuda")
            ],
        ),
    ]
#else
    let cudaBuildPlugins: [Target.PluginUsage] = []
    let cudaPackageDependencies: [Package.Dependency] = []
    let cudaTargets: [Target] = []
#endif

/// Leaves out mlx's debug-only checks in release builds, as its CMake build does.
let releaseWithoutDebugChecks: CXXSetting = .define("NDEBUG", .when(configuration: .release))

/// Additional include roots for the CUDA build, colon-separated.
///
/// The CMake build fetches cudnn-frontend and CUTLASS itself, but SwiftPM has no
/// equivalent, so `cudnn_utils.cpp` and the `quantized/qmm` kernels cannot find
/// their headers unless the roots are supplied here.
let extraCudaIncludePaths =
    (Context.environment["MLX_CUDA_INCLUDE_PATHS"] ?? "")
    .split(separator: ":")
    .map(String.init)
    .filter { !$0.isEmpty }

/// CCCL headers used to compile device code and to JIT at runtime.
///
/// Defaults to the copy shipped with the CUDA toolkit. MLX pins its own CCCL
/// version, so allow pointing at that copy instead when the two differ.
let cudaCcclDir = Context.environment["MLX_CCCL_DIR"] ?? "/usr/local/cuda/include/cccl"

let noMetalCmlxExcludes = [
    // Exclude Metal backend files, but keep no_metal.cpp for stubs
    // "mlx/mlx/backend/metal/no_metal.cpp",
    "mlx/mlx/backend/metal/allocator.cpp",
    "mlx/mlx/backend/metal/binary.cpp",
    "mlx/mlx/backend/metal/compiled.cpp",
    "mlx/mlx/backend/metal/conv.cpp",
    "mlx/mlx/backend/metal/copy.cpp",
    "mlx/mlx/backend/metal/cross_entropy.cpp",
    "mlx/mlx/backend/metal/custom_kernel.cpp",
    "mlx/mlx/backend/metal/device.cpp",
    "mlx/mlx/backend/metal/device_info.cpp",
    "mlx/mlx/backend/metal/distributed.cpp",
    "mlx/mlx/backend/metal/eval.cpp",
    "mlx/mlx/backend/metal/event.cpp",
    "mlx/mlx/backend/metal/fence.cpp",
    "mlx/mlx/backend/metal/fft.cpp",
    "mlx/mlx/backend/metal/gated_delta_update.cpp",
    "mlx/mlx/backend/metal/hadamard.cpp",
    "mlx/mlx/backend/metal/indexing.cpp",
    "mlx/mlx/backend/metal/jit_kernels.cpp",
    "mlx/mlx/backend/metal/logsumexp.cpp",
    "mlx/mlx/backend/metal/matmul.cpp",
    "mlx/mlx/backend/metal/metal.cpp",
    "mlx/mlx/backend/metal/normalization.cpp",
    "mlx/mlx/backend/metal/primitives.cpp",
    "mlx/mlx/backend/metal/quantized.cpp",
    "mlx/mlx/backend/metal/reduce.cpp",
    "mlx/mlx/backend/metal/resident.cpp",
    "mlx/mlx/backend/metal/rope.cpp",
    "mlx/mlx/backend/metal/scaled_dot_product_attention.cpp",
    "mlx/mlx/backend/metal/scan.cpp",
    "mlx/mlx/backend/metal/slicing.cpp",
    "mlx/mlx/backend/metal/softmax.cpp",
    "mlx/mlx/backend/metal/sort.cpp",
    "mlx/mlx/backend/metal/ternary.cpp",
    "mlx/mlx/backend/metal/unary.cpp",
    "mlx/mlx/backend/metal/utils.cpp",
    "mlx/mlx/backend/metal/kernels",  // Exclude kernels directory
    "mlx/mlx/backend/metal/jit",  // Exclude jit directory
]

let noCudaCmlxExcludes = [
    // Exclude CUDA backend files, but keep no_cuda.cpp for stubs
    // mlx/mlx/backend/cuda/no_cuda.cpp
    "mlx/mlx/backend/cuda/allocator.cpp",
    "mlx/mlx/backend/cuda/compiled.cpp",
    "mlx/mlx/backend/cuda/conv.cpp",
    "mlx/mlx/backend/cuda/cublas_utils.cpp",
    "mlx/mlx/backend/cuda/cudnn_utils.cpp",
    "mlx/mlx/backend/cuda/cusolver_utils.cpp",
    "mlx/mlx/backend/cuda/custom_kernel.cpp",
    "mlx/mlx/backend/cuda/delayload.cpp",
    "mlx/mlx/backend/cuda/device_info.cpp",
    "mlx/mlx/backend/cuda/device.cpp",
    "mlx/mlx/backend/cuda/dirs.cpp",
    "mlx/mlx/backend/cuda/eval.cpp",
    "mlx/mlx/backend/cuda/fence.cpp",
    "mlx/mlx/backend/cuda/fft.cu",
    "mlx/mlx/backend/cuda/indexing.cpp",
    "mlx/mlx/backend/cuda/jit_module.cpp",
    "mlx/mlx/backend/cuda/load.cpp",
    "mlx/mlx/backend/cuda/matmul.cpp",
    "mlx/mlx/backend/cuda/primitives.cpp",
    "mlx/mlx/backend/cuda/scaled_dot_product_attention.cpp",
    "mlx/mlx/backend/cuda/slicing.cpp",
    "mlx/mlx/backend/cuda/utils.cpp",
    "mlx/mlx/backend/cuda/wddm.cpp",
    "mlx/mlx/backend/cuda/worker.cpp",
    "mlx/mlx/backend/cuda/binary",
    "mlx/mlx/backend/cuda/conv",
    "mlx/mlx/backend/cuda/copy",
    "mlx/mlx/backend/cuda/device",
    "mlx/mlx/backend/cuda/gemms",
    "mlx/mlx/backend/cuda/quantized",
    "mlx/mlx/backend/cuda/reduce",
    "mlx/mlx/backend/cuda/steel",
    "mlx/mlx/backend/cuda/unary",
]

#if os(Linux)
    let platformExcludes: [String]
    let cxxSettings: [CXXSetting]
    let linkerSettings: [LinkerSetting]
    let mlxSwiftExcludes: [String]

    if Context.environment["SPM_CUDA"] != "0" {
        // Linux with CUDA

        platformExcludes =
            [
                "framework",
                "include-framework",
                "metal-cpp",

                "mlx/mlx/backend/no_gpu",
                "mlx/mlx/backend/cuda/no_cuda.cpp",
                "mlx/mlx/backend/cuda/quantized/no_qqmm_impl.cpp",
                "mlx/mlx/backend/cuda/gemms/cublas_gemm_batched_12_0.cpp",
                "mlx/mlx/backend/no_cpu",  // Exclude no_cpu backend on Linux, use cpu instead
                "mlx/mlx/backend/cpu/gemms/bnns.cpp",  // macOS Accelerate version
                "mlx-conditional",
                "mlx-c/mlx/c/metal.cpp",

                "mlx/mlx/backend/cuda/delayload.cpp",  // For Windows
                "mlx/mlx/backend/cuda/wddm.cpp",

                // built by the CudaBuild plugin (nvcc), not by SwiftPM
                "mlx/mlx/backend/cuda/quantized/qmm",
            ] + noMetalCmlxExcludes

        cxxSettings =
            [
                .unsafeFlags(["-I/usr/local/cuda/include"]),
                .unsafeFlags(["-I\(cudaCcclDir)"]),
                .define("MLX_CCCL_DIR", to: "\"\(cudaCcclDir)\""),
                // No NDEBUG here: the CudaBuild plugin compiles the .cu files without it, and
                // mlx's Allocator has debug-only members, so both halves must agree.
            ] + extraCudaIncludePaths.map { .unsafeFlags(["-I\($0)"]) }

        linkerSettings = [
            .linkedLibrary("gfortran", .when(platforms: [.linux])),
            .linkedLibrary("blas", .when(platforms: [.linux])),
            .linkedLibrary("lapack", .when(platforms: [.linux])),
            .linkedLibrary("openblas", .when(platforms: [.linux])),
            .unsafeFlags(["-L/usr/local/cuda/lib64"]),
            .unsafeFlags(["-L/usr/local/cuda/lib64/stubs"]),
            .linkedLibrary("cusolver"),
            .linkedLibrary("cudnn"),
            .linkedLibrary("cublas"),
            .linkedLibrary("cublasLt"),
            .linkedLibrary("nvrtc"),
            .linkedLibrary("cudart"),
            .linkedLibrary("cuda"),
        ]

        mlxSwiftExcludes = [
            "GPU+Metal.swift",
            "MLXArray+Metal.swift",
        ]
    } else {
        // Linux without CUDA (CPU only)

        platformExcludes =
            [
                "framework",
                "include-framework",
                "metal-cpp",

                "mlx/mlx/backend/gpu",  // Exclude GPU backend on Linux, use no_gpu instead
                "mlx/mlx/backend/no_cpu",  // Exclude no_cpu backend on Linux, use cpu instead
                "mlx/mlx/backend/cpu/gemms/bnns.cpp",  // macOS Accelerate version
                "mlx-conditional",
                "mlx-c/mlx/c/metal.cpp",

                "mlx-c/mlx/c/fast.cpp",  // Exclude on Linux - calls metal_kernel unconditionally

            ] + noMetalCmlxExcludes + noCudaCmlxExcludes

        cxxSettings = [releaseWithoutDebugChecks]

        linkerSettings = [
            .linkedLibrary("gfortran", .when(platforms: [.linux])),
            .linkedLibrary("blas", .when(platforms: [.linux])),
            .linkedLibrary("lapack", .when(platforms: [.linux])),
            .linkedLibrary("openblas", .when(platforms: [.linux])),
        ]

        mlxSwiftExcludes = [
            "GPU+Metal.swift",
            "GPU+CUDA.swift",
            "MLXArray+Metal.swift",
            "MLXFast.swift",
            "MLXFastKernel.swift",
        ]
    }
#else
    // Apple's platforms with Metal

    let platformExcludes: [String] =
        [
            // selected conditionally by mlx-conditional -- these are #included by
            // the wrappers there so they must not also be built directly
            "mlx/mlx/backend/cpu/compiled.cpp",
            "mlx/mlx/backend/cpu/jit_compiler.cpp",
            "mlx/mlx/distributed/jaccl/no_jaccl.cpp",

            // TEMPORARY: replaced by mlx-conditional/quantized_conditional.cpp
            // (Mac Catalyst build fix) until the fix lands upstream
            "mlx/mlx/backend/cpu/quantized.cpp",

            // opt-out of these backends (using metal)
            "mlx/mlx/backend/no_gpu",
            "mlx/mlx/backend/no_cpu",
            "mlx/mlx/backend/metal/no_metal.cpp",

            // bnns instead of simd (accelerate)
            "mlx/mlx/backend/cpu/gemms/simd_fp16.cpp",
            "mlx/mlx/backend/cpu/gemms/simd_bf16.cpp",
        ] + noCudaCmlxExcludes

    let cxxSettings: [CXXSetting] = [
        .headerSearchPath("metal-cpp"),
        .headerSearchPath("mlx/mlx/distributed/jaccl/lib"),

        .define("MLX_USE_ACCELERATE"),
        .define("MLX_USE_JACCL", .when(traits: ["JACCL"])),
        .define("ACCELERATE_NEW_LAPACK"),
        .define("_METAL_"),
        .define("SWIFTPM_BUNDLE", to: "\"mlx-swift_Cmlx\""),
        .define("METAL_PATH", to: "\"default.metallib\""),
        releaseWithoutDebugChecks,
    ]

    let linkerSettings: [LinkerSetting] = [
        .linkedFramework("Foundation"),
        .linkedFramework("Metal"),
        .linkedFramework("Accelerate"),
    ]

    let mlxSwiftExcludes: [String] = [
        "GPU+CUDA.swift"
    ]
#endif

let cmlx = Target.target(
    name: "Cmlx",
    path: "Source/Cmlx",
    exclude: platformExcludes + [
        // vendor docs
        "vendor-README.md",

        // example code
        "mlx-c/examples",

        // vendored library, include header only
        "json",

        // vendored library
        "fmt/test",
        "fmt/doc",
        "fmt/support",
        "fmt/src/os.cc",
        "fmt/src/fmt.cc",

        // these are selected conditionally
        "mlx/mlx/backend/no_cpu/compiled.cpp",

        // mlx files that are not part of the build
        "mlx/ACKNOWLEDGMENTS.md",
        "mlx/CMakeLists.txt",
        "mlx/CODE_OF_CONDUCT.md",
        "mlx/CONTRIBUTING.md",
        "mlx/LICENSE",
        "mlx/MANIFEST.in",
        "mlx/README.md",
        "mlx/benchmarks",
        "mlx/cmake",
        "mlx/docs",
        "mlx/examples",
        "mlx/mlx.pc.in",
        "mlx/pyproject.toml",
        "mlx/python",
        "mlx/setup.py",
        "mlx/tests",
        "mlx/build",

        // build variants (we are opting _out_ of these)
        "mlx/mlx/io/no_safetensors.cpp",
        "mlx/mlx/io/gguf.cpp",
        "mlx/mlx/io/gguf_quants.cpp",

        // see PrepareMetalShaders -- don't build the kernels in place
        "mlx/mlx/backend/metal/kernels",
        "mlx/mlx/backend/metal/nojit_kernels.cpp",

        // distributed backends: enable ring, disable MPI + NCCL.  JACCL is
        // built through mlx-conditional on macOS when the JACCL trait is
        // enabled, so its sources are excluded here.
        "mlx/mlx/distributed/mpi/mpi.cpp",
        "mlx/mlx/distributed/ring/no_ring.cpp",
        "mlx/mlx/distributed/nccl/nccl.cpp",
        "mlx/mlx/distributed/jaccl/jaccl.cpp",
        "mlx/mlx/distributed/jaccl/lib",
    ],
    cSettings: [
        .headerSearchPath("mlx"),
        .headerSearchPath("mlx-c"),
        .headerSearchPath("mlx-generated/cuda"),
    ],
    cxxSettings: cxxSettings + [
        .headerSearchPath("mlx"),
        .headerSearchPath("mlx-c"),
        .headerSearchPath("json/single_include/nlohmann"),
        .headerSearchPath("fmt/include"),
        .define("MLX_VERSION", to: "\"0.32.0\""),
        .disableWarning("shorten-64-to-32"),
    ],
    linkerSettings: linkerSettings,
    plugins: cudaBuildPlugins,
)

let package = Package(
    name: "mlx-swift",

    platforms: [
        .macOS("14.0"),
        .iOS(.v17),
        .tvOS(.v17),
        .visionOS(.v1),
    ],

    products: [
        // main targets
        .library(name: "MLX", targets: ["MLX"]),
        .library(name: "MLXRandom", targets: ["MLXRandom"]),
        .library(name: "MLXNN", targets: ["MLXNN"]),
        .library(name: "MLXOptimizers", targets: ["MLXOptimizers"]),
        .library(name: "MLXFFT", targets: ["MLXFFT"]),
        .library(name: "MLXLinalg", targets: ["MLXLinalg"]),
        .library(name: "MLXFast", targets: ["MLXFast"]),
    ],
    traits: [
        .trait(
            name: "JACCL",
            description:
                "Builds the JACCL distributed backend (RDMA over Thunderbolt 5) on macOS. Disable it to leave the backend out of an app that does not run distributed MLX."
        ),
        .default(enabledTraits: ["JACCL"]),
    ],
    dependencies: [
        // for Complex type
        .package(url: "https://github.com/apple/swift-numerics", from: "1.0.0")
    ] + cudaPackageDependencies,
    targets: [
        cmlx,
        .testTarget(
            name: "CmlxTests",
            dependencies: ["Cmlx"]
        ),

        .target(
            name: "MLX",
            dependencies: [
                "Cmlx",
                .product(name: "Numerics", package: "swift-numerics"),
            ],
            exclude: mlxSwiftExcludes,
            swiftSettings: [
                .enableExperimentalFeature("StrictConcurrency")
            ]
        ),
        .target(
            name: "MLXRandom",
            dependencies: ["MLX"],
            swiftSettings: [
                .enableExperimentalFeature("StrictConcurrency")
            ]
        ),
        .target(
            name: "MLXFast",
            dependencies: ["MLX", "Cmlx"],
            swiftSettings: [
                .enableExperimentalFeature("StrictConcurrency")
            ]
        ),
        .target(
            name: "MLXNN",
            dependencies: ["MLX"],
            swiftSettings: [
                .enableExperimentalFeature("StrictConcurrency")
            ]
        ),
        .target(
            name: "MLXOptimizers",
            dependencies: ["MLX", "MLXNN"],
            swiftSettings: [
                .enableExperimentalFeature("StrictConcurrency")
            ]
        ),
        .target(
            name: "MLXFFT",
            dependencies: ["MLX"],
            swiftSettings: [
                .enableExperimentalFeature("StrictConcurrency")
            ]
        ),
        .target(
            name: "MLXLinalg",
            dependencies: ["MLX"],
            swiftSettings: [
                .enableExperimentalFeature("StrictConcurrency")
            ]
        ),

        .testTarget(
            name: "MLXTests",
            dependencies: [
                "MLX", "MLXNN", "MLXOptimizers",
            ]
        ),
        .testTarget(
            name: "MLXIntegrationTests",
            dependencies: [
                "MLX", "MLXNN", "MLXOptimizers",
            ]
        ),

        // ------
        // Example programs

        .executableTarget(
            name: "Example1",
            dependencies: ["MLX"],
            path: "Source/Examples",
            sources: ["Example1.swift"]
        ),
        .executableTarget(
            name: "Tutorial",
            dependencies: ["MLX"],
            path: "Source/Examples",
            sources: ["Tutorial.swift"]
        ),
        .executableTarget(
            name: "CustomFunctionExample",
            dependencies: ["MLX"],
            path: "Source/Examples",
            sources: ["CustomFunctionExample.swift"]
        ),
        .executableTarget(
            name: "CustomFunctionExampleSimple",
            dependencies: ["MLX"],
            path: "Source/Examples",
            sources: ["CustomFunctionExampleSimple.swift"]
        ),
        // Deterministic reproduction of the CompiledFunction/evalLock
        // lock-order inversion.  A wedged run deadlocks its threads
        // permanently, so it is deliberately kept out of the test bundle and
        // built as its own executable.
        .executableTarget(
            name: "CompileLockRepro",
            dependencies: ["MLX"],
            path: "Source/CompileLockRepro",
            swiftSettings: [
                .enableExperimentalFeature("StrictConcurrency")
            ]
        ),
    ] + cudaTargets,
    cxxLanguageStandard: .gnucxx20
)

if Context.environment["MLX_SWIFT_BUILD_DOC"] == "1"
    || Context.environment["SPI_GENERATE_DOCS"] == "1"
{
    // docc builder
    package.dependencies.append(
        .package(url: "https://github.com/apple/swift-docc-plugin", from: "1.3.0")
    )
}

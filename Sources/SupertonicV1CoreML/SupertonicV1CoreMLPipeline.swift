import CoreML
import Foundation

/// Minimal reference pipeline for the fixed-shape Supertonic v1 Core ML export.
///
/// This file intentionally does not own text normalization/tokenization. Apps
/// should reuse their existing Supertonic v1 preprocessing, then build the two
/// externalized embedding tensors expected by the Core ML packages:
///
/// - duration predictor: `text_embed` shape [1, 64, 300]
/// - text encoder: `text_embed` shape [1, 256, 300]
public final class SupertonicV1CoreMLPipeline {
    public struct VoiceStyle {
        public let ttl: MLMultiArray
        public let dp: MLMultiArray
    }

    public struct Result {
        public let wav: [Float]
        public let durationSeconds: Float
    }

    private let durationPredictor: MLModel
    private let textEncoder: MLModel
    private let vectorEstimator: MLModel
    private let vocoder: MLModel

    public let maxTextLen = 300
    public let latentLen = 288
    public let latentDim = 144
    public let sampleRate = 44_100

    public init(modelDirectory: URL, computeUnits: MLComputeUnits = .all) throws {
        let config = MLModelConfiguration()
        config.computeUnits = computeUnits

        durationPredictor = try Self.loadModel(
            modelDirectory.appendingPathComponent("duration_predictor_mlprogram.mlpackage"),
            configuration: config
        )
        textEncoder = try Self.loadModel(
            modelDirectory.appendingPathComponent("text_encoder_mlprogram.mlpackage"),
            configuration: config
        )
        vectorEstimator = try Self.loadModel(
            modelDirectory.appendingPathComponent("vector_estimator_mlprogram.mlpackage"),
            configuration: config
        )
        vocoder = try Self.loadModel(
            modelDirectory.appendingPathComponent("vocoder_mlprogram.mlpackage"),
            configuration: config
        )
    }

    public static func loadVoiceStyleBin(_ url: URL) throws -> VoiceStyle {
        let data = try Data(contentsOf: url)
        guard data.count >= 48 else {
            throw NSError(domain: "SupertonicV1CoreML", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "Voice style is too small: \(url.path)"
            ])
        }

        let dims: [Int64] = data.withUnsafeBytes { raw in
            Array(raw.bindMemory(to: Int64.self)[0..<6])
        }
        let ttlCount = Int(dims[0] * dims[1] * dims[2])
        let dpCount = Int(dims[3] * dims[4] * dims[5])
        let ttlBytes = ttlCount * MemoryLayout<Float>.size
        let dpBytes = dpCount * MemoryLayout<Float>.size
        guard data.count == 48 + ttlBytes + dpBytes else {
            throw NSError(domain: "SupertonicV1CoreML", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "Voice style size mismatch: \(url.path)"
            ])
        }

        let ttl = try MLMultiArray(
            shape: [NSNumber(value: dims[0]), NSNumber(value: dims[1]), NSNumber(value: dims[2])],
            dataType: .float32
        )
        let dp = try MLMultiArray(
            shape: [NSNumber(value: dims[3]), NSNumber(value: dims[4]), NSNumber(value: dims[5])],
            dataType: .float32
        )

        data.copyBytes(
            to: ttl.dataPointer.assumingMemoryBound(to: UInt8.self),
            from: 48..<(48 + ttlBytes)
        )
        data.copyBytes(
            to: dp.dataPointer.assumingMemoryBound(to: UInt8.self),
            from: (48 + ttlBytes)..<(48 + ttlBytes + dpBytes)
        )
        return VoiceStyle(ttl: ttl, dp: dp)
    }

    public func synthesize(
        textMask: MLMultiArray,
        durationTextEmbed: MLMultiArray,
        encoderTextEmbed: MLMultiArray,
        voice: VoiceStyle,
        steps: Int,
        speed: Float = 1.0
    ) throws -> Result {
        let durationOut = try predict(durationPredictor, inputs: [
            "style_dp": voice.dp,
            "text_mask": textMask,
            "text_embed": durationTextEmbed
        ])
        guard let rawDuration = durationOut["duration"] else {
            throw missingOutput("duration")
        }
        let durationSeconds = max(readScalar(rawDuration) / max(speed, 0.01), 0.05)

        let textEncoderOut = try predict(textEncoder, inputs: [
            "style_ttl": voice.ttl,
            "text_mask": textMask,
            "text_embed": encoderTextEmbed
        ])
        guard let textEmb = textEncoderOut["text_emb"] else {
            throw missingOutput("text_emb")
        }

        let (latent, latentMask) = try makeInitialLatent(durationSeconds: durationSeconds)
        var currentLatent = latent
        let totalStep = try makeScalar(Float(steps))

        for step in 0..<steps {
            let vectorOut = try predict(vectorEstimator, inputs: [
                "noisy_latent": currentLatent,
                "text_emb": textEmb,
                "style_ttl": voice.ttl,
                "latent_mask": latentMask,
                "text_mask": textMask,
                "current_step": try makeScalar(Float(step)),
                "total_step": totalStep
            ])
            guard let denoised = vectorOut["denoised_latent"] else {
                throw missingOutput("denoised_latent")
            }
            currentLatent = denoised
        }

        let vocoderOut = try predict(vocoder, inputs: ["latent": currentLatent])
        guard let wavTensor = vocoderOut["wav_tts"] else {
            throw missingOutput("wav_tts")
        }
        let wav = readFloats(wavTensor)
        let trimCount = min(Int(durationSeconds * Float(sampleRate)), wav.count)
        return Result(wav: Array(wav.prefix(trimCount)), durationSeconds: durationSeconds)
    }

    public func makeTextMask(validLength: Int) throws -> MLMultiArray {
        let mask = try MLMultiArray(
            shape: [1, 1, maxTextLen].map { NSNumber(value: $0) },
            dataType: .float32
        )
        let ptr = mask.dataPointer.bindMemory(to: Float.self, capacity: mask.count)
        for index in 0..<maxTextLen {
            ptr[index] = index < validLength ? 1 : 0
        }
        return mask
    }

    /// Loads a Core ML model from either a compiled `.mlmodelc` directory or a
    /// raw `.mlpackage`. When given a `.mlpackage`, the model is compiled with
    /// `MLModel.compileModel(at:)` first. Apps that ship compiled resources
    /// through Xcode can pass the `.mlmodelc` directly to skip compilation at
    /// runtime.
    private static func loadModel(_ url: URL, configuration: MLModelConfiguration) throws -> MLModel {
        let resolvedURL: URL
        if url.pathExtension == "mlpackage" {
            resolvedURL = try MLModel.compileModel(at: url)
        } else {
            resolvedURL = url
        }
        return try MLModel(contentsOf: resolvedURL, configuration: configuration)
    }

    private func makeInitialLatent(durationSeconds: Float) throws -> (MLMultiArray, MLMultiArray) {
        let latent = try MLMultiArray(shape: [1, latentDim, latentLen].map { NSNumber(value: $0) }, dataType: .float32)
        let mask = try MLMultiArray(shape: [1, 1, latentLen].map { NSNumber(value: $0) }, dataType: .float32)

        let validLatent = min(Int(ceil(durationSeconds * Float(sampleRate) / 3072.0)), latentLen)
        let latentPtr = latent.dataPointer.bindMemory(to: Float.self, capacity: latent.count)
        for index in 0..<latent.count {
            latentPtr[index] = randomNormal()
        }

        let maskPtr = mask.dataPointer.bindMemory(to: Float.self, capacity: mask.count)
        for index in 0..<latentLen {
            maskPtr[index] = index < validLatent ? 1 : 0
        }
        return (latent, mask)
    }

    private func predict(_ model: MLModel, inputs: [String: MLMultiArray]) throws -> [String: MLMultiArray] {
        let provider = try MLDictionaryFeatureProvider(
            dictionary: inputs.mapValues { MLFeatureValue(multiArray: $0) }
        )
        let output = try model.prediction(from: provider)
        var result: [String: MLMultiArray] = [:]
        for name in output.featureNames {
            result[name] = output.featureValue(for: name)?.multiArrayValue
        }
        return result
    }

    private func makeScalar(_ value: Float) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: [1], dataType: .float32)
        array.dataPointer.bindMemory(to: Float.self, capacity: 1)[0] = value
        return array
    }

    private func readScalar(_ array: MLMultiArray) -> Float {
        readFloats(array).first ?? 0
    }

    private func readFloats(_ array: MLMultiArray) -> [Float] {
        let ptr = array.dataPointer.bindMemory(to: Float.self, capacity: array.count)
        return Array(UnsafeBufferPointer(start: ptr, count: array.count))
    }

    private func randomNormal() -> Float {
        let u1 = max(Float.random(in: 0..<1), 1e-6)
        let u2 = Float.random(in: 0..<1)
        return sqrt(-2 * log(u1)) * cos(2 * Float.pi * u2)
    }

    private func missingOutput(_ name: String) -> NSError {
        NSError(domain: "SupertonicV1CoreML", code: 3, userInfo: [
            NSLocalizedDescriptionKey: "Missing model output: \(name)"
        ])
    }
}

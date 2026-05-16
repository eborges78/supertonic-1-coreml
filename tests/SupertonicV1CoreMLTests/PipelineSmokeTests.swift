import XCTest
import CoreML
@testable import SupertonicV1CoreML

/// End-to-end smoke test for the Supertonic v1 Core ML pipeline.
///
/// The test does not validate audio quality. It validates that:
/// - the four `.mlpackage` artifacts load with CPU compute units
/// - the pipeline executes from duration prediction through the vocoder
/// - the returned waveform has a sensible length and contains finite samples
/// - a PCM 16-bit WAV file can be written from the output
///
/// Tokenization is intentionally not exercised here. Random `text_embed`
/// tensors are used so the test stays self-contained and reproducible.
final class PipelineSmokeTests: XCTestCase {
    func testSynthesizeProducesFiniteWaveformAndWritesWav() throws {
        let repoRoot = Self.repoRoot()
        let modelDir = repoRoot.appendingPathComponent("models/supertonic-v1/coreml")
        let voiceURL = repoRoot.appendingPathComponent("resources/supertonic-v1/voice_styles/F1.bin")

        guard FileManager.default.fileExists(atPath: modelDir.path) else {
            throw XCTSkip("Core ML packages not found at \(modelDir.path). Run `git lfs pull`.")
        }
        guard FileManager.default.fileExists(atPath: voiceURL.path) else {
            throw XCTSkip("Voice style not found at \(voiceURL.path). Run `git lfs pull`.")
        }

        let pipeline = try SupertonicV1CoreMLPipeline(
            modelDirectory: modelDir,
            computeUnits: .cpuOnly
        )
        let voice = try SupertonicV1CoreMLPipeline.loadVoiceStyleBin(voiceURL)

        let textMask = try pipeline.makeTextMask(validLength: 60)
        let durationTextEmbed = try Self.makeRandomArray(shape: [1, 64, pipeline.maxTextLen])
        let encoderTextEmbed = try Self.makeRandomArray(shape: [1, 256, pipeline.maxTextLen])

        let result = try pipeline.synthesize(
            textMask: textMask,
            durationTextEmbed: durationTextEmbed,
            encoderTextEmbed: encoderTextEmbed,
            voice: voice,
            steps: 2
        )

        XCTAssertGreaterThan(result.wav.count, 0, "Vocoder returned an empty waveform")
        XCTAssertGreaterThan(result.durationSeconds, 0, "Duration predictor returned a non-positive value")
        XCTAssertLessThanOrEqual(result.wav.count, pipeline.sampleRate * 30)

        let badSamples = result.wav.contains { $0.isNaN || $0.isInfinite }
        XCTAssertFalse(badSamples, "Waveform contains NaN or Infinite samples")

        let outDir = Self.artifactDirectory()
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        let outURL = outDir.appendingPathComponent("smoke-\(UUID().uuidString).wav")
        try WaveformWriter.writePCM16(
            samples: result.wav,
            sampleRate: pipeline.sampleRate,
            to: outURL
        )

        let attrs = try FileManager.default.attributesOfItem(atPath: outURL.path)
        let size = (attrs[.size] as? NSNumber)?.intValue ?? 0
        XCTAssertGreaterThan(size, 44, "WAV file is suspiciously small")
        print("Wrote WAV: \(outURL.path) — \(result.wav.count) samples, \(result.durationSeconds)s, \(size) bytes")
    }

    // MARK: - Helpers

    private static func repoRoot() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // PipelineSmokeTests.swift
            .deletingLastPathComponent() // SupertonicV1CoreMLTests
            .deletingLastPathComponent() // Tests
    }

    private static func artifactDirectory() -> URL {
        if let dir = ProcessInfo.processInfo.environment["SUPERTONIC_TEST_OUT_DIR"] {
            return URL(fileURLWithPath: dir)
        }
        return FileManager.default.temporaryDirectory.appendingPathComponent("supertonic-v1-tests")
    }

    private static func makeRandomArray(shape: [Int]) throws -> MLMultiArray {
        let array = try MLMultiArray(
            shape: shape.map { NSNumber(value: $0) },
            dataType: .float32
        )
        let ptr = array.dataPointer.bindMemory(to: Float.self, capacity: array.count)
        for index in 0..<array.count {
            ptr[index] = Float.random(in: -0.1...0.1)
        }
        return array
    }
}

/// Minimal PCM 16-bit mono WAV writer used to produce a CI artifact.
enum WaveformWriter {
    static func writePCM16(samples: [Float], sampleRate: Int, to url: URL) throws {
        let bytesPerSample = 2
        let dataBytes = samples.count * bytesPerSample
        var data = Data()
        data.append(contentsOf: Array("RIFF".utf8))
        data.append(UInt32(36 + dataBytes).leBytes)
        data.append(contentsOf: Array("WAVE".utf8))
        data.append(contentsOf: Array("fmt ".utf8))
        data.append(UInt32(16).leBytes)
        data.append(UInt16(1).leBytes)
        data.append(UInt16(1).leBytes)
        data.append(UInt32(sampleRate).leBytes)
        data.append(UInt32(sampleRate * bytesPerSample).leBytes)
        data.append(UInt16(UInt16(bytesPerSample)).leBytes)
        data.append(UInt16(16).leBytes)
        data.append(contentsOf: Array("data".utf8))
        data.append(UInt32(dataBytes).leBytes)
        for sample in samples {
            let clipped = max(-1.0, min(1.0, sample))
            let scaled = Int16(clipped * Float(Int16.max))
            data.append(scaled.leBytes)
        }
        try data.write(to: url, options: .atomic)
    }
}

private extension FixedWidthInteger {
    var leBytes: Data {
        var value = self.littleEndian
        return withUnsafeBytes(of: &value) { Data($0) }
    }
}

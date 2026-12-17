// Isolated local text experiment. One base64 JPEG per line on standard input.
// Print one JSON result per input. No filenames or category strings reach Vision.
import Foundation
import Vision

struct Reading: Encodable {
    let languages: [String]
    let revision: Int
    let text: [String]
}

func recognize(_ bytes: Data) throws -> Reading {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = false
    let supported = try request.supportedRecognitionLanguages()
    let languages = ["sv-SE", "en-US"].filter { supported.contains($0) }
    if !languages.isEmpty { request.recognitionLanguages = languages }
    let handler = VNImageRequestHandler(data: bytes, options: [:])
    try handler.perform([request])
    let lines = (request.results ?? []).compactMap { observation -> String? in
        let box = observation.boundingBox
        guard (0.2...0.8).contains(box.midX), (0.2...0.8).contains(box.midY) else { return nil }
        return observation.topCandidates(1).first?.string
    }
    return Reading(languages: languages, revision: request.revision, text: lines)
}

do {
    let encoder = JSONEncoder()
    while let line = readLine() {
        try autoreleasepool {
            guard let bytes = Data(base64Encoded: line) else { throw CocoaError(.fileReadCorruptFile) }
            let result = try recognize(bytes)
            let data = try encoder.encode(result)
            FileHandle.standardOutput.write(data + Data([10]))
        }
    }
} catch {
    FileHandle.standardError.write(Data("Vision failed: \(error)\n".utf8))
    exit(1)
}

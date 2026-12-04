import Foundation
import Vision

// Input is a bounded PNG of the selected area; no file or URL is accepted.
do {
    let image = FileHandle.standardInput.readDataToEndOfFile()
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["zh-Hans", "zh-Hant", "en-US"]
    request.usesLanguageCorrection = false
    try VNImageRequestHandler(data: image).perform([request])
    let lines = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
    print(String(lines.joined(separator: "\n").prefix(600)))
} catch {
    exit(1)
}

import Foundation

let imStart = "<|im_start|>"
let imEnd = "<|im_end|>"
let captionStart = "<|caption_start|>"
let captionEnd = "<|caption_end|>"
let lyricsStart = "<|lyrics_start|>"
let lyricsEnd = "<|lyrics_end|>"
let audioStart = "<|audio_start|>"

let specialTagRegex = try! NSRegularExpression(pattern: #"<\|([^|]*)\|>"#)
let leadingTagsRegex = try! NSRegularExpression(pattern: #"^[ \t]*((?:\[[^\]]+\][ \t]*)+)"#)
let headingRegex = try! NSRegularExpression(pattern: #"^\s{0,3}#{1,6}\s+"#)
let bulletRegex = try! NSRegularExpression(pattern: #"^\s*[*+-]\s+"#)
let boldRegex = try! NSRegularExpression(pattern: #"\*\*([^*]+)\*\*"#)
let italicRegex = try! NSRegularExpression(pattern: #"(?<!\*)\*([^*\n]+)\*(?!\*)"#)
let ruleRegex = try! NSRegularExpression(pattern: #"^\s*[-*_]{3,}\s*$"#, options: .anchorsMatchLines)
let sectionTagRegex = try! NSRegularExpression(pattern: #"\[([^\]]+)\]"#)

public func cleanCaption(_ caption: String) -> String {
    let nsCaption = caption as NSString
    var text = specialTagRegex.stringByReplacingMatches(
        in: caption, range: NSRange(location: 0, length: nsCaption.length)
    ) { match, _, _ in
        let inner = nsCaption.substring(with: match.range(at: 1))
            .trimmingCharacters(in: .whitespaces)
        let parts = inner.split(maxSplits: 1, whereSeparator: \.isWhitespace).map(String.init)
        return parts.count == 2 ? "\(parts[0]) is \(parts[1])" : inner
    }
    var linesOut: [String] = []
    for raw in text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline).map(String.init) {
        var line = replaceAll(headingRegex, in: raw, with: "")
        line = replaceAll(bulletRegex, in: line, with: "")
        while true {
            let updated = replaceAll(boldRegex, in: line, with: "$1")
            if updated == line { break }
            line = updated
        }
        line = replaceAll(italicRegex, in: line, with: "$1")
        linesOut.append(line.rstrip())
    }
    text = linesOut.joined(separator: "\n")
    text = replaceAll(ruleRegex, in: text, with: "")
    text = text.replacingOccurrences(of: "• ", with: "")
    text = text.replacingOccurrences(of: "    ", with: "")
    while text.contains("\n\n") {
        text = text.replacingOccurrences(of: "\n\n", with: "\n")
    }
    return text
}

public func normalizeLyrics(_ lyrics: String) -> String {
    var output: [String] = []
    for line in lyrics.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline).map(String.init) {
        let nsLine = line as NSString
        if let match = leadingTagsRegex.firstMatch(
            in: line, range: NSRange(location: 0, length: nsLine.length))
        {
            output.append(
                nsLine.substring(with: match.range(at: 1)).trimmingCharacters(in: .whitespaces))
        } else {
            output.append(line)
        }
    }
    var text = output.joined(separator: "\n")
    text = text.replacingOccurrences(of: "] ", with: "]\n")
    text = text.replacingOccurrences(of: " [", with: "\n[")
    text = text.replacingOccurrences(of: " ^ ", with: "\n")
    let nsText = text as NSString
    text = sectionTagRegex.stringByReplacingMatches(
        in: text, range: NSRange(location: 0, length: nsText.length)
    ) { match, _, _ in
        "[\(nsText.substring(with: match.range(at: 1)).lowercased())]"
    }
    return "[start]\n\(text)"
}

public func assemblePrompt(caption: String, lyrics: String) -> String {
    "\(imStart)\(captionStart)\(cleanCaption(caption))\(captionEnd)\(lyricsStart)\(normalizeLyrics(lyrics))\(lyricsEnd)\(imEnd)\(audioStart)"
}

private func replaceAll(_ regex: NSRegularExpression, in text: String, with template: String) -> String {
    regex.stringByReplacingMatches(
        in: text,
        range: NSRange(location: 0, length: (text as NSString).length),
        withTemplate: template
    )
}

private extension String {
    func rstrip() -> String {
        var end = endIndex
        while end > startIndex {
            let prev = index(before: end)
            if self[prev].isWhitespace && self[prev] != "\n" && self[prev] != "\r" {
                end = prev
            } else {
                break
            }
        }
        return String(self[..<end])
    }
}

private extension NSRegularExpression {
    func stringByReplacingMatches(
        in string: String,
        range: NSRange,
        replacer: (NSTextCheckingResult, String, UnsafeMutablePointer<ObjCBool>) -> String
    ) -> String {
        let ns = string as NSString
        let matches = matches(in: string, range: range)
        var result = ""
        var cursor = 0
        var stop = ObjCBool(false)
        for match in matches {
            if match.range.location > cursor {
                result += ns.substring(with: NSRange(location: cursor, length: match.range.location - cursor))
            }
            result += replacer(match, string, &stop)
            cursor = match.range.location + match.range.length
            if stop.boolValue { break }
        }
        if cursor < ns.length {
            result += ns.substring(from: cursor)
        }
        return result
    }
}

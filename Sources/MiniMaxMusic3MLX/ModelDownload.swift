import Foundation
import Hub

public enum ModelDownload {
    public static let repoID = "mikoy92/MiniMax-Music3-MLX-4bit"

    public static let requiredPaths = [
        "vocoder/config.json",
        "condition_encoder/config.json",
        "transformer/config.json",
        "language_model/config.json",
        "rvq_depth_decoder/config.json",
        "tokenizer/tokenizer.json",
    ]

    public static var defaultDirectory: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appending(path: "MiniMaxMusic")
    }

    public static func isReady(at root: URL) -> Bool {
        requiredPaths.allSatisfy { path in
            FileManager.default.fileExists(atPath: root.appending(path: path).path)
        }
    }

    public static func download(
        progress: @escaping @Sendable (Double) -> Void = { _ in }
    ) async throws -> URL {
        try FileManager.default.createDirectory(at: defaultDirectory, withIntermediateDirectories: true)
        let api = HubApi(downloadBase: defaultDirectory)
        let root = try await api.snapshot(from: Hub.Repo(id: repoID)) { snapshot in
            progress(snapshot.fractionCompleted)
        }
        guard isReady(at: root) else {
            throw ModelDownloadError.incomplete(root)
        }
        return root
    }
}

public enum ModelDownloadError: Error, LocalizedError {
    case incomplete(URL)

    public var errorDescription: String? {
        switch self {
        case .incomplete(let url):
            "MiniMax-Music3 4-bit download is incomplete at \(url.path)"
        }
    }
}

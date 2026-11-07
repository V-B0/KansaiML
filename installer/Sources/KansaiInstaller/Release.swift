import CryptoKit
import Foundation

/// Where releases come from. The repository is a build setting (Info.plist key KansaiRepo, "owner/name"); KANSAI_INSTALL_API replaces the
/// whole releases URL (the test suite points it at a local server) and KANSAI_INSTALL_ZIP skips the network for a package already on disk.
enum Source {
    static var repo: String {
        (Bundle.main.object(forInfoDictionaryKey: "KansaiRepo") as? String) ?? ProcessInfo.processInfo.environment["KANSAI_REPO"] ?? "V-B0/KansaiML"
    }
    static var apiURL: URL {
        if let custom = ProcessInfo.processInfo.environment["KANSAI_INSTALL_API"], let u = URL(string: custom) { return u }
        return URL(string: "https://api.github.com/repos/\(repo)/releases/latest")!
    }
    static var pageURL: URL { URL(string: "https://github.com/\(repo)/releases")! }

    /// A file on this Mac or a server on loopback.
    static func isLoopback(_ u: URL?) -> Bool {
        guard let u else { return false }
        if u.isFileURL { return true }
        let host = (u.host ?? "").lowercased().trimmingCharacters(in: CharacterSet(charactersIn: "[]"))
        return host == "127.0.0.1" || host == "::1" || host == "localhost"
    }

    /// True for the tests' and developers' sources only: a package on disk (KANSAI_INSTALL_ZIP) or a releases URL on this machine.
    /// The hooks that change what is trusted (KANSAI_INSTALL_PUBKEY, KANSAI_INSTALL_ALLOW_UNSIGNED) apply to nothing else.
    static var isLocal: Bool { ProcessInfo.processInfo.environment["KANSAI_INSTALL_ZIP"] != nil || isLoopback(apiURL) }
}

/// What the installer trusts. A release is trusted only if its `<package>.sha256` carries a valid Ed25519 signature (`.sha256.sig`) by
/// the release key built into this installer (Info.plist KansaiSigningKey, from KANSAI_SIGNING_PUBKEY at build time); the checksum file
/// then vouches for the package. GitHub serving both files is not enough on its own.
enum Trust {
    static var env: [String: String] { ProcessInfo.processInfo.environment }

    static var embeddedKey: String? {
        guard let s = (Bundle.main.object(forInfoDictionaryKey: "KansaiSigningKey") as? String)?.trimmingCharacters(in: .whitespacesAndNewlines), !s.isEmpty else { return nil }
        return s
    }

    /// KANSAI_INSTALL_PUBKEY, honoured only for a local source (the tests): elsewhere a hostile environment could swap the trust root.
    static var overrideKey: String? {
        guard Source.isLocal, let s = env["KANSAI_INSTALL_PUBKEY"]?.trimmingCharacters(in: .whitespacesAndNewlines), !s.isEmpty else { return nil }
        return s
    }

    /// No key at all is allowed only with KANSAI_INSTALL_ALLOW_UNSIGNED=1 and a local source (a development build).
    static var allowUnsigned: Bool { env["KANSAI_INSTALL_ALLOW_UNSIGNED"] == "1" && Source.isLocal }

    /// The key downloads are checked against, and where it came from; nil when there is none.
    static func key() throws -> (key: Curve25519.Signing.PublicKey, origin: String)? {
        if let o = overrideKey { return (try parse(o), "KANSAI_INSTALL_PUBKEY") }
        if let e = embeddedKey { return (try parse(e), "the built-in release key") }
        return nil
    }

    static func parse(_ b64: String) throws -> Curve25519.Signing.PublicKey {
        guard let d = Data(base64Encoded: b64), d.count == 32, let k = try? Curve25519.Signing.PublicKey(rawRepresentation: d) else { throw InstallError.badKey }
        return k
    }

    /// `signature` is the text of a .sig file: base64 of 64 bytes, whitespace around it ignored.
    static func verify(_ data: Data, signature: Data, key: Curve25519.Signing.PublicKey) -> Bool {
        let text = String(decoding: signature, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        guard let sig = Data(base64Encoded: text), sig.count == 64 else { return false }
        return key.isValidSignature(sig, for: data)
    }
}

/// What the installer needs to know about a published release: its version and the two files that matter, the package and its checksum.
struct ReleaseInfo: Equatable {
    var tag: String
    var packageURL: URL
    var packageName: String
    var packageSize: Int64
    var checksumURL: URL?
    var signatureURL: URL? = nil
    var notes: String

    var version: String { tag.hasPrefix("v") ? String(tag.dropFirst()) : tag }

    static func parse(_ data: Data) throws -> ReleaseInfo {
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any], let tag = json["tag_name"] as? String else {
            throw InstallError.badRelease("the release answer has no tag")
        }
        let assets = (json["assets"] as? [[String: Any]]) ?? []
        func asset(_ test: (String) -> Bool) -> [String: Any]? { assets.first { test(($0["name"] as? String) ?? "") } }
        guard let pkg = asset({ $0.hasSuffix("-macos-arm64.zip") && $0.hasPrefix("KansaiML-") && !$0.hasPrefix("KansaiML-Installer") }),
              let name = pkg["name"] as? String, let urlString = pkg["browser_download_url"] as? String, let url = URL(string: urlString) else {
            throw InstallError.badRelease("release \(tag) has no macOS package yet")
        }
        func link(_ n: String) -> URL? { asset({ $0 == n }).flatMap { ($0["browser_download_url"] as? String).flatMap(URL.init(string:)) } }
        return ReleaseInfo(tag: tag, packageURL: url, packageName: name, packageSize: (pkg["size"] as? NSNumber)?.int64Value ?? 0,
                           checksumURL: link(name + ".sha256"), signatureURL: link(name + ".sha256.sig"), notes: (json["body"] as? String) ?? "")
    }
}

enum InstallError: LocalizedError {
    case unsupported(String)
    case network(String)
    case badRelease(String)
    case checksum(expected: String, got: String)
    case missingChecksum
    case unpack(String)
    case copy(String)
    case python(String)
    case commandLine(String)
    case missingSignature(String)
    case badSignature
    case noKey
    case badKey
    case notLocal(String)

    var errorDescription: String? {
        switch self {
        case .unsupported(let s): return s
        case .network(let s): return "Network problem: \(s)"
        case .badRelease(let s): return "Release problem: \(s)"
        case .checksum(let e, let g): return "The download does not match its checksum (expected \(e.prefix(12))..., got \(g.prefix(12))...). Nothing was installed."
        case .missingChecksum: return "The release has no checksum file, so the download cannot be verified. Nothing was installed."
        case .unpack(let s): return "Could not unpack the package: \(s)"
        case .copy(let s): return "Could not copy the app: \(s)"
        case .python(let s): return s
        case .commandLine(let s): return "KansaiML.app was installed, but the kansai command line was not: \(s)"
        case .missingSignature(let s): return "The release has no signature for its checksum (\(s)), so the download can't be trusted. Nothing was installed."
        case .badSignature: return "The release's checksum file is not signed by KansaiML's release key: the signature doesn't match. Nothing was installed."
        case .noKey: return "This installer was built without KansaiML's release-signing key, so it can't check a download. Get the installer from the releases page. Nothing was installed."
        case .badKey: return "The release-signing key this installer was given is malformed. Nothing was installed."
        case .notLocal(let s): return "Test settings (KANSAI_INSTALL_PUBKEY, KANSAI_INSTALL_ALLOW_UNSIGNED) apply only to files on this Mac, and \(s) isn't. Nothing was installed."
        }
    }
}

/// Fetches the release description and downloads files, reporting progress.
final class Net: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    private var progress: ((Int64, Int64) -> Void)?
    private var continuation: CheckedContinuation<URL, Error>?
    /// No cache anywhere: every release description, checksum and signature is read fresh (a cached answer could be stale, or planted).
    static var configuration: URLSessionConfiguration {
        let c = URLSessionConfiguration.ephemeral
        c.urlCache = nil
        c.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        return c
    }
    private static let plain = URLSession(configuration: configuration)
    private lazy var session = URLSession(configuration: Net.configuration, delegate: self, delegateQueue: nil)

    static func request(_ url: URL) -> URLRequest {
        var r = URLRequest(url: url)
        r.cachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        r.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
        r.setValue("KansaiML-Installer", forHTTPHeaderField: "User-Agent")
        r.timeoutInterval = 30
        return r
    }

    func latestRelease() async throws -> ReleaseInfo {
        if Source.apiURL.isFileURL { return try ReleaseInfo.parse(Data(contentsOf: Source.apiURL)) }
        do {
            let (data, response) = try await Net.plain.data(for: Net.request(Source.apiURL))
            if let http = response as? HTTPURLResponse, http.statusCode != 200 {
                if http.statusCode == 404 { throw InstallError.badRelease("no release has been published yet") }
                throw InstallError.network("GitHub answered \(http.statusCode)")
            }
            return try ReleaseInfo.parse(data)
        } catch let e as InstallError { throw e } catch { throw InstallError.network(error.localizedDescription) }
    }

    /// A small file's exact bytes (a checksum or a signature), at most `limit` bytes.
    func data(_ url: URL, limit: Int = 4096) async throws -> Data {
        let data: Data
        if url.isFileURL { data = try Data(contentsOf: url) }
        else {
            do {
                let (d, response) = try await Net.plain.data(for: Net.request(url))
                if let http = response as? HTTPURLResponse, http.statusCode != 200 { throw InstallError.network("\(url.lastPathComponent) answered \(http.statusCode)") }
                data = d
            } catch let e as InstallError { throw e } catch { throw InstallError.network(error.localizedDescription) }
        }
        guard data.count <= limit else { throw InstallError.badRelease("\(url.lastPathComponent) is larger than a checksum or signature can be") }
        return data
    }

    func download(_ url: URL, progress: @escaping (Int64, Int64) -> Void) async throws -> URL {
        if url.isFileURL {
            let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("kansaiml-\(UUID().uuidString).zip")
            try FileManager.default.copyItem(at: url, to: tmp)
            let size = (try? FileManager.default.attributesOfItem(atPath: tmp.path)[.size] as? Int64) ?? 0
            progress(size, size)
            return tmp
        }
        self.progress = progress
        return try await withCheckedThrowingContinuation { (c: CheckedContinuation<URL, Error>) in
            self.continuation = c
            var r = URLRequest(url: url)
            r.cachePolicy = .reloadIgnoringLocalAndRemoteCacheData
            r.setValue("KansaiML-Installer", forHTTPHeaderField: "User-Agent")
            session.downloadTask(with: r).resume()
        }
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64, totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64) {
        progress?(totalBytesWritten, totalBytesExpectedToWrite)
    }
    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        if let http = downloadTask.response as? HTTPURLResponse, http.statusCode != 200 {
            continuation?.resume(throwing: InstallError.network("the download answered \(http.statusCode)")); continuation = nil; return
        }
        // The system deletes `location` when this returns: move it somewhere that stays.
        let keep = FileManager.default.temporaryDirectory.appendingPathComponent("kansaiml-\(UUID().uuidString).zip")
        do { try FileManager.default.moveItem(at: location, to: keep); continuation?.resume(returning: keep) }
        catch { continuation?.resume(throwing: InstallError.network(error.localizedDescription)) }
        continuation = nil
    }
    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if let error, let c = continuation { c.resume(throwing: InstallError.network(error.localizedDescription)); continuation = nil }
    }
}

func sha256(of file: URL) throws -> String {
    let handle = try FileHandle(forReadingFrom: file)
    defer { try? handle.close() }
    var hasher = SHA256()
    while let chunk = try handle.read(upToCount: 1 << 20), !chunk.isEmpty { hasher.update(data: chunk) }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
}

/// A tiny version comparison: "0.9.1" < "0.10.0".
func isNewer(_ a: String, than b: String) -> Bool {
    let pa = a.split(separator: ".").map { Int($0.filter(\.isNumber)) ?? 0 }, pb = b.split(separator: ".").map { Int($0.filter(\.isNumber)) ?? 0 }
    for i in 0..<max(pa.count, pb.count) {
        let x = i < pa.count ? pa[i] : 0, y = i < pb.count ? pb[i] : 0
        if x != y { return x > y }
    }
    return false
}

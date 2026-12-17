import CryptoKit
import Foundation

/// Streams contract and model-bundle binaries into app-private storage, enforcing exact byte-size
/// and SHA-256 verification before promoting files out of temporary storage. Uses an ephemeral
/// URLSession with redirects disabled and request-scoped Bearer authorization matching Android's
/// ArtifactDownloader / ArtifactHttpClient invariants.
@objc(ArtifactService)
final class ArtifactService: NSObject, URLSessionTaskDelegate {
  private static let sha256Pattern = try! NSRegularExpression(pattern: "^[0-9a-f]{64}$")
  private static let chunkBytes = 64 * 1024
  private static let quarantineRetentionSeconds: TimeInterval = 24 * 60 * 60

  private let queue: OperationQueue = {
    let q = OperationQueue()
    q.name = "com.fedlearn.mobile.artifact-download"
    q.maxConcurrentOperationCount = 1
    return q
  }()

  @objc
  static func requiresMainQueueSetup() -> Bool {
    return false
  }

  @objc(fetchArtifact:sha256:byteSize:credentialOrigin:token:resolver:rejecter:)
  func fetchArtifact(
    _ urlString: String,
    sha256: String,
    byteSize: Double,
    credentialOrigin: String,
    token: String,
    resolver resolve: @escaping RCTPromiseResolveBlock,
    rejecter reject: @escaping RCTPromiseRejectBlock
  ) {
    queue.addOperation {
      do {
        let localPath = try self.downloadAndVerify(
          urlString: urlString,
          sha256: sha256,
          byteSize: Int64(byteSize),
          credentialOrigin: credentialOrigin,
          token: token
        )
        resolve(localPath)
      } catch let err as ArtifactDownloadError {
        reject(err.code, err.code, err)
      } catch {
        reject("ARTIFACT_DOWNLOAD_FAILED", error.localizedDescription, error)
      }
    }
  }

  // Disable automatic redirects so bearer credentials are never forwarded across origins.
  func urlSession(
    _ session: URLSession,
    task: URLSessionTask,
    willPerformHTTPRedirection response: HTTPURLResponse,
    newRequest request: URLRequest,
    completionHandler: @escaping (URLRequest?) -> Void
  ) {
    completionHandler(nil)
  }

  private func downloadAndVerify(
    urlString: String,
    sha256: String,
    byteSize: Int64,
    credentialOrigin: String,
    token: String
  ) throws -> String {
    let shaRange = NSRange(location: 0, length: sha256.utf16.count)
    guard byteSize >= 0,
          Self.sha256Pattern.firstMatch(in: sha256, options: [], range: shaRange) != nil else {
      throw ArtifactDownloadError(code: "ARTIFACT_INVALID_DESCRIPTOR", message: "Invalid sha256 or byteSize")
    }

    guard let targetUrl = URL(string: urlString),
          let scopeUrl = URL(string: credentialOrigin),
          let targetScheme = targetUrl.scheme?.lowercased(),
          let scopeScheme = scopeUrl.scheme?.lowercased(),
          targetScheme == "http" || targetScheme == "https",
          scopeScheme == "http" || scopeScheme == "https",
          scopeUrl.user == nil,
          scopeUrl.password == nil,
          scopeUrl.query == nil,
          scopeUrl.fragment == nil,
          scopeUrl.path.isEmpty || scopeUrl.path == "/" else {
      throw ArtifactDownloadError(code: "ARTIFACT_AUTH_SCOPE_MISMATCH", message: "Invalid credential scope")
    }

    if token.unicodeScalars.contains(where: { $0.value <= 0x20 || $0.value == 0x7f }) {
      throw ArtifactDownloadError(code: "ARTIFACT_AUTH_SCOPE_MISMATCH", message: "Invalid credential token")
    }

    if !token.isEmpty {
      let targetPort = targetUrl.port ?? (targetScheme == "https" ? 443 : 80)
      let scopePort = scopeUrl.port ?? (scopeScheme == "https" ? 443 : 80)
      guard targetScheme == scopeScheme,
            targetUrl.host?.lowercased() == scopeUrl.host?.lowercased(),
            targetPort == scopePort,
            targetUrl.user == nil,
            targetUrl.password == nil else {
        throw ArtifactDownloadError(code: "ARTIFACT_AUTH_SCOPE_MISMATCH", message: "Credential origin mismatch")
      }
    }

    let fm = FileManager.default
    let docsDir = fm.urls(for: .documentDirectory, in: .userDomainMask).first!
    let artifactsDir = docsDir.appendingPathComponent("artifacts", isDirectory: true)
    let tmpDir = artifactsDir.appendingPathComponent("tmp", isDirectory: true)
    let quarantineDir = artifactsDir.appendingPathComponent("quarantine", isDirectory: true)

    cleanQuarantine(dir: quarantineDir, fm: fm)

    let targetFile = artifactsDir.appendingPathComponent(sha256, isDirectory: false)
    if fm.fileExists(atPath: targetFile.path),
       let attrs = try? fm.attributesOfItem(atPath: targetFile.path),
       let existingSize = attrs[.size] as? NSNumber,
       existingSize.int64Value == byteSize,
       (try? fileSha256(url: targetFile)) == sha256 {
      return targetFile.path
    }

    try fm.createDirectory(at: artifactsDir, withIntermediateDirectories: true)
    try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)

    let partFile = tmpDir.appendingPathComponent("\(sha256).part", isDirectory: false)
    try? fm.removeItem(at: partFile)

    var request = URLRequest(url: targetUrl)
    request.httpShouldHandleCookies = false
    request.setValue("fedlearn-mobile", forHTTPHeaderField: "X-FedLearn-Client")
    if !token.isEmpty {
      request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
    }

    let config = URLSessionConfiguration.ephemeral
    config.httpCookieStorage = nil
    config.httpShouldSetCookies = false
    config.urlCache = nil
    let session = URLSession(configuration: config, delegate: self, delegateQueue: nil)
    defer { session.invalidateAndCancel() }

    let downloadedTempUrl = try performDownload(session: session, request: request)
    defer { try? fm.removeItem(at: downloadedTempUrl) }

    do {
      try fm.moveItem(at: downloadedTempUrl, to: partFile)
    } catch {
      try? fm.copyItem(at: downloadedTempUrl, to: partFile)
    }

    let attrs = try fm.attributesOfItem(atPath: partFile.path)
    let actualSize = (attrs[.size] as? NSNumber)?.int64Value ?? -1
    if actualSize != byteSize {
      quarantineFile(partFile, quarantineDir: quarantineDir, sha256: sha256, fm: fm)
      throw ArtifactDownloadError(code: "ARTIFACT_SIZE_MISMATCH", message: "Artifact byte size mismatch")
    }

    let actualSha = try fileSha256(url: partFile)
    if actualSha != sha256 {
      quarantineFile(partFile, quarantineDir: quarantineDir, sha256: sha256, fm: fm)
      throw ArtifactDownloadError(code: "ARTIFACT_HASH_MISMATCH", message: "Artifact SHA-256 mismatch")
    }

    if fm.fileExists(atPath: targetFile.path) {
      try? fm.removeItem(at: targetFile)
    }
    try fm.moveItem(at: partFile, to: targetFile)
    return targetFile.path
  }

  private func performDownload(session: URLSession, request: URLRequest) throws -> URL {
    let sem = DispatchSemaphore(value: 0)
    var tempUrl: URL?
    var httpResponse: HTTPURLResponse?
    var downloadErr: Error?

    let task = session.downloadTask(with: request) { url, resp, err in
      tempUrl = url
      httpResponse = resp as? HTTPURLResponse
      downloadErr = err
      sem.signal()
    }
    task.resume()
    sem.wait()

    if let downloadErr {
      throw downloadErr
    }
    guard let http = httpResponse else {
      throw ArtifactDownloadError(code: "ARTIFACT_HTTP_EMPTY", message: "Missing HTTP response")
    }
    guard http.statusCode == 200 else {
      throw ArtifactDownloadError(code: "ARTIFACT_HTTP_\(http.statusCode)", message: "Artifact download HTTP \(http.statusCode)")
    }
    guard let url = tempUrl else {
      throw ArtifactDownloadError(code: "ARTIFACT_HTTP_EMPTY", message: "Empty response body")
    }
    return url
  }

  private func fileSha256(url: URL) throws -> String {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    var hasher = SHA256()
    while true {
      let chunk = try handle.read(upToCount: Self.chunkBytes) ?? Data()
      if chunk.isEmpty { break }
      hasher.update(data: chunk)
    }
    let digest = hasher.finalize()
    return digest.map { String(format: "%02x", $0) }.joined()
  }

  private func quarantineFile(_ partFile: URL, quarantineDir: URL, sha256: String, fm: FileManager) {
    try? fm.createDirectory(at: quarantineDir, withIntermediateDirectories: true)
    let dest = quarantineDir.appendingPathComponent("\(sha256)-\(DispatchTime.now().uptimeNanoseconds)")
    try? fm.moveItem(at: partFile, to: dest)
  }

  private func cleanQuarantine(dir: URL, fm: FileManager) {
    guard let entries = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.contentModificationDateKey]) else {
      return
    }
    let cutoff = Date().addingTimeInterval(-Self.quarantineRetentionSeconds)
    for entry in entries {
      if let values = try? entry.resourceValues(forKeys: [.contentModificationDateKey]),
         let modified = values.contentModificationDate,
         modified < cutoff {
        try? fm.removeItem(at: entry)
      }
    }
  }
}

private struct ArtifactDownloadError: Error {
  let code: String
  let message: String
}

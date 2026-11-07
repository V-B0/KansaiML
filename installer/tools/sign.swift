// Release signing for KansaiML: Ed25519 (CryptoKit Curve25519.Signing) over a file's exact bytes.
//
//   swift installer/tools/sign.swift keygen PRIVATE_KEY_FILE
//       Makes a key pair. Writes the 32-byte private key, base64 and a newline, to PRIVATE_KEY_FILE (created with mode 0600; refuses to
//       overwrite an existing file). Prints the public key to stdout: one line, base64 of its 32 raw bytes (44 characters).
//   swift installer/tools/sign.swift pubkey PRIVATE_KEY_FILE
//       Prints the public key of an existing private key, in the same format.
//   swift installer/tools/sign.swift sign PRIVATE_KEY_FILE FILE
//       Writes FILE.sig: base64 of the 64-byte signature over FILE's bytes (88 characters) and a newline. Replaces an older FILE.sig.
//       Prints the path of FILE.sig to stdout.
//   swift installer/tools/sign.swift verify PUBKEY_B64 FILE SIGFILE
//       Exit 0 and "ok" on stdout if SIGFILE holds a valid signature of FILE by PUBKEY_B64; exit 1 and the reason on stderr otherwise.
//
// Any failure exits 1 with a message on stderr. Base64 is standard (RFC 4648, with padding); surrounding whitespace is ignored on input.
// The installer embeds the public key (Info.plist KansaiSigningKey, set by installer/build.sh from KANSAI_SIGNING_PUBKEY) and checks
// <package>.sha256.sig against <package>.sha256 before it trusts the checksum.
import CryptoKit
import Foundation

func fail(_ s: String) -> Never {
    FileHandle.standardError.write(Data(("sign.swift: " + s + "\n").utf8))
    exit(1)
}

func readBase64(_ path: String, bytes: Int, what: String) -> Data {
    guard let text = try? String(contentsOfFile: path, encoding: .utf8) else { fail("can't read \(what) \(path)") }
    return decode(text, bytes: bytes, what: what)
}

func decode(_ text: String, bytes: Int, what: String) -> Data {
    guard let d = Data(base64Encoded: text.trimmingCharacters(in: .whitespacesAndNewlines)), d.count == bytes else {
        fail("\(what) isn't base64 of \(bytes) bytes")
    }
    return d
}

func privateKey(_ path: String) -> Curve25519.Signing.PrivateKey {
    do { return try Curve25519.Signing.PrivateKey(rawRepresentation: readBase64(path, bytes: 32, what: "private key")) }
    catch { fail("bad private key: \(error)") }
}

let args = Array(CommandLine.arguments.dropFirst())
switch (args.first, args.count) {
case ("keygen", 2):
    let path = args[1]
    let key = Curve25519.Signing.PrivateKey()
    let fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0o600)
    if fd < 0 { fail(errno == EEXIST ? "\(path) already exists; not overwriting it" : "can't create \(path): \(String(cString: strerror(errno)))") }
    let line = Data((key.rawRepresentation.base64EncodedString() + "\n").utf8)
    let written = line.withUnsafeBytes { write(fd, $0.baseAddress, line.count) }
    close(fd)
    if written != line.count { fail("couldn't write \(path)") }
    print(key.publicKey.rawRepresentation.base64EncodedString())
case ("pubkey", 2):
    print(privateKey(args[1]).publicKey.rawRepresentation.base64EncodedString())
case ("sign", 3):
    let key = privateKey(args[1])
    guard let data = FileManager.default.contents(atPath: args[2]) else { fail("can't read \(args[2])") }
    let sig: Data
    do { sig = try key.signature(for: data) } catch { fail("signing failed: \(error)") }
    let out = args[2] + ".sig"
    do { try Data((sig.base64EncodedString() + "\n").utf8).write(to: URL(fileURLWithPath: out), options: .atomic) }
    catch { fail("can't write \(out): \(error.localizedDescription)") }
    print(out)
case ("verify", 4):
    let pub: Curve25519.Signing.PublicKey
    do { pub = try Curve25519.Signing.PublicKey(rawRepresentation: decode(args[1], bytes: 32, what: "public key")) }
    catch { fail("bad public key: \(error)") }
    guard let data = FileManager.default.contents(atPath: args[2]) else { fail("can't read \(args[2])") }
    let sig = readBase64(args[3], bytes: 64, what: "signature")
    if pub.isValidSignature(sig, for: data) { print("ok") } else { fail("the signature doesn't match") }
default:
    fail("""
    usage:
      sign.swift keygen PRIVATE_KEY_FILE
      sign.swift pubkey PRIVATE_KEY_FILE
      sign.swift sign PRIVATE_KEY_FILE FILE
      sign.swift verify PUBKEY_B64 FILE SIGFILE
    """)
}

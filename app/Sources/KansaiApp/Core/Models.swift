import Foundation

// What `kansai <command> --json` prints, as python/kansai/cli.py builds it. Field names keep the JSON's snake_case so each one can be
// found in cli.py by name. Everything the app doesn't strictly need is optional, so a newer `kansai` that adds fields still parses.

/// Any JSON value: for the audit log's free-form details and for error objects.
enum JSONValue: Codable, Equatable, CustomStringConvertible {
    case null, bool(Bool), number(Double), string(String), array([JSONValue]), object([String: JSONValue])

    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() { self = .null }
        else if let b = try? c.decode(Bool.self) { self = .bool(b) }
        else if let n = try? c.decode(Double.self) { self = .number(n) }
        else if let s = try? c.decode(String.self) { self = .string(s) }
        else if let a = try? c.decode([JSONValue].self) { self = .array(a) }
        else { self = .object(try c.decode([String: JSONValue].self)) }
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        switch self {
        case .null: try c.encodeNil()
        case .bool(let b): try c.encode(b)
        case .number(let n): try c.encode(n)
        case .string(let s): try c.encode(s)
        case .array(let a): try c.encode(a)
        case .object(let o): try c.encode(o)
        }
    }

    var isEmpty: Bool {
        switch self {
        case .null: return true
        case .array(let a): return a.isEmpty
        case .object(let o): return o.isEmpty
        default: return false
        }
    }

    var description: String {
        switch self {
        case .null: return "null"
        case .bool(let b): return b ? "true" : "false"
        case .number(let n): return n == n.rounded() && abs(n) < 1e15 ? String(Int(n)) : String(format: "%.2f", n)
        case .string(let s): return s
        case .array(let a): return a.map(\.description).joined(separator: ",")
        case .object(let o): return o.keys.sorted().map { "\($0)=\(o[$0]!.description)" }.joined(separator: ",")
        }
    }
}

/// `{"error": "..."}`, printed on failure with exit status 1.
struct CLIErrorJSON: Decodable { var error: String }

/// Shares of the whole machine, 0...1, per resource.
struct Shares: Codable, Equatable {
    var cpu: Double?
    var gpu: Double?
    var ram: Double?
    subscript(_ r: String) -> Double? {
        switch r { case "cpu": return cpu; case "gpu": return gpu; default: return ram }
    }
}

// MARK: status

struct StatusInfo: Codable, Equatable {
    var machine: MachineInfo
    var limits: LimitsInfo
    var reading: Reading?
    var runs: [RunEntry]
    var version: String?

    var currentRun: RunEntry? { runs.first(where: \.current) }
}

struct MachineInfo: Codable, Equatable {
    var name: String
    var chip: String?
    var cores: Int?
    var ram_gb: Double?
}

/// `limits` in `status`, and what `limits --json` prints.
struct LimitsInfo: Codable, Equatable {
    var cpu: Double
    var gpu: Double
    var ram: Double
    var adaptive: Bool
    var pause_below: Double
    var margin: Double?
}

/// One reading of the machine (`SystemProbe.snapshot` in python/kansai/resources.py), or `{"error": ...}` where there is no probe.
struct Reading: Codable, Equatable {
    var cpu_total: Double?
    var cpu_self: Double?
    var gpu_total: Double?
    var gpu_self: Double?
    var ram_available: Double?
    var ram_self: Double?
    var ram_total: Double?
    var pressure: Int?
    var error: String?

    var pressureName: String {
        switch pressure { case 1: return "normal"; case 2: return "warning"; case 4: return "critical"; default: return pressure.map(String.init) ?? "-" }
    }
}

struct HostLock: Codable, Equatable {
    var pid: Int?
    var port: Int?
    var fingerprint: String?
}

struct RunEntry: Codable, Equatable, Identifiable {
    var name: String
    var kind: String            // "hosted" or "joined"
    var role: String?
    var host: HostLock?         // hosted: the running host's lock, or nil
    var address: String?        // joined: the host's address
    var current: Bool
    var id: String { name }
    var hosted: Bool { kind == "hosted" }
}

// MARK: members

struct Member: Codable, Equatable, Identifiable {
    var id: String
    var name: String
    var role: String
    var removed: Bool
    var permissions: [String]
    var machines: [MemberMachine]
}

struct MemberMachine: Codable, Equatable, Identifiable {
    var id: String
    var name: String
    var suspended: Bool
    var removed: Bool
    var permissions: [String]
    var live: Live?
}

/// A machine's latest report to the host (`work` sends it), with `online` set by the host.
struct Live: Codable, Equatable {
    var paused: Bool?
    var reason: String?
    var allowed: Shares?
    var ceiling: Shares?
    var floor: Shares?
    var working: Bool?
    var note: String?
    var t: Double?
    var online: Bool?
}

struct InviteInfo: Codable, Equatable, Identifiable {
    var id: String
    var role: String?           // nil: another machine for an existing user
    var for_user: String?
    var by: String?
    var expires: Double
    var uses: Int
}

/// What `invite --json` prints. The code is shown once and kept nowhere.
struct NewInvite: Codable, Equatable {
    var code: String
    var run: String?
    var address: String?
    var expires_in: Double?
}

struct LogEntry: Codable, Equatable, Identifiable {
    var seq: Int
    var t: Double
    var actor: String?
    var action: String
    var detail: [String: JSONValue]
    var id: Int { seq }
}

// MARK: host, work, join, create

/// The one line `host --json` prints once it listens.
struct HostStarted: Codable, Equatable {
    var run: String
    var running: Bool?
    var port: Int
    var address: String
    var fingerprint: String
    var discovery: String?
}

/// One line of `work --json`.
struct WorkReport: Codable, Equatable {
    var paused: Bool
    var reason: String?
    var allowed: Shares?
    var ceiling: Shares?
    var floor: Shares?
    var last_sleep: Double?
    var working: Bool?
    var note: String?
    var run: String?
    var t: Double?
}

struct WhoAmI: Codable, Equatable {
    var run: String?
    var user: String?
    var user_name: String?
    var role: String?
    var permissions: [String]?
    var machine: String?
    var machine_name: String?
}

struct JoinResult: Codable, Equatable {
    var run: String
    var address: String
    var whoami: WhoAmI
}

struct CreateResult: Codable, Equatable {
    var run: String
    var user: String
    var machine: String
}

/// The permissions and roles of python/kansai/collab.py, in its order.
enum Collab {
    static let permissions = ["view", "train", "trusted_updates", "download_model", "upload_data", "invite", "manage_members", "manage_run"]
    static let assignableRoles = ["admin", "trusted", "worker", "viewer"]
    static let rank = ["viewer": 0, "worker": 1, "trusted": 2, "admin": 3, "owner": 4]

    static func label(_ permission: String) -> String { permission.replacingOccurrences(of: "_", with: " ") }
}

func pct(_ x: Double?) -> String { x.map { String(format: "%.0f%%", $0 * 100) } ?? "-" }

/// `kansai community`: whether KansaiML's owner has opened Kansai Odysseus 1.0, the community run (a signed announcement on the
/// website, checked against the key KansaiML trusts). Only `verified` announcements carry the run's details.
struct CommunityStatus: Codable, Equatable {
    var announced: Bool
    var verified: Bool
    var open: Bool
    var run: String?
    var status: String?
    var summary: String?
    var opens: String?
    var reason: String?
    var join: CommunityJoin?
    var links: [CommunityLink]?
}
struct CommunityJoin: Codable, Equatable { var how: String?; var host: String?; var fingerprint: String? }
struct CommunityLink: Codable, Equatable { var title: String?; var url: String }

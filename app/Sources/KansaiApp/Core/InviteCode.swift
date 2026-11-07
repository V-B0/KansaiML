import Foundation

/// Invite codes, checked the way `kansai` checks them (`check_digit` and `normalize_code` in python/kansai/collab.py): 16 digits, shown
/// as four groups of four, the last of which is the Luhn check digit of the other fifteen. A mistyped digit is caught before anything
/// is sent anywhere.
enum InviteCode {
    /// The Luhn check digit for a string of digits.
    static func checkDigit(_ digits: String) -> Character {
        var total = 0
        for (i, ch) in digits.reversed().enumerated() {
            let d = (ch.wholeNumberValue ?? 0) * (i % 2 == 0 ? 2 : 1)
            total += d > 9 ? d - 9 : d
        }
        return Character(String((10 - total % 10) % 10))
    }

    enum Check: Equatable {
        case incomplete(Int)    // digits so far
        case ok(String)         // the 16 digits
        case typo               // 16 digits whose last doesn't match
        case malformed          // too many digits, or other characters
    }

    /// The code typed with or without spaces and dashes, as `normalize_code` sees it.
    static func check(_ code: String) -> Check {
        let digits = code.filter { $0 != " " && $0 != "-" }
        guard digits.allSatisfy({ $0.isASCII && $0.isNumber }) else { return .malformed }
        if digits.count < 16 { return .incomplete(digits.count) }
        if digits.count > 16 { return .malformed }
        return checkDigit(String(digits.prefix(15))) == digits.last! ? .ok(digits) : .typo
    }

    /// "1234567890123452" -> "1234-5678-9012-3452".
    static func grouped(_ digits: String) -> String {
        let d = Array(digits.filter(\.isNumber))
        return stride(from: 0, to: d.count, by: 4).map { String(d[$0..<min($0 + 4, d.count)]) }.joined(separator: "-")
    }

    /// A valid code from fifteen digits (the demo and the self-test use it).
    static func make(_ fifteen: String) -> String { grouped(fifteen + String(checkDigit(fifteen))) }
}

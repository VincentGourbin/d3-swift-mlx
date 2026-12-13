// PythonJSON.swift - `json.dumps(value, ensure_ascii=False)` byte for byte
// Copyright 2026 Vincent Gourbin
//
// A state, instruction or option given as JSON is shown to the model as the reference writes it
// (`d3_format.describe`): separators ", " and ": ", non-ASCII characters kept, floats as Python's `repr`.

import Foundation

public enum PythonJSON {
    /// `json.dumps(value, ensure_ascii=False)`; with `sortKeys` and `compact`, the reference's
    /// `json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))`.
    public static func dumps(_ value: JSONValue, sortKeys: Bool = false, compact: Bool = false) -> String {
        var out = ""
        write(value, into: &out, sortKeys: sortKeys, comma: compact ? "," : ", ", colon: compact ? ":" : ": ")
        return out
    }

    private static func write(_ value: JSONValue, into out: inout String, sortKeys: Bool, comma: String, colon: String) {
        switch value {
        case .null: out += "null"
        case .bool(let b): out += b ? "true" : "false"
        case .int(let i): out += String(i)
        case .bigInt(let digits): out += digits
        case .double(let d): out += floatRepr(d)
        case .string(let s): writeString(s, into: &out)
        case .array(let items):
            out += "["
            for (n, item) in items.enumerated() {
                if n > 0 { out += comma }
                write(item, into: &out, sortKeys: sortKeys, comma: comma, colon: colon)
            }
            out += "]"
        case .object(let object):
            out += "{"
            // Python sorts str keys by code point.
            let keys = sortKeys ? object.keys.sorted { Array($0.unicodeScalars.map(\.value)).lexicographicallyPrecedes($1.unicodeScalars.map(\.value)) } : object.keys
            for (n, key) in keys.enumerated() {
                if n > 0 { out += comma }
                writeString(key, into: &out)
                out += colon
                write(object[key]!, into: &out, sortKeys: sortKeys, comma: comma, colon: colon)
            }
            out += "}"
        }
    }

    /// `json.encoder.py_encode_basestring`: only `"`, `\`, and control characters are escaped.
    static func writeString(_ s: String, into out: inout String) {
        out += "\""
        for scalar in s.unicodeScalars {
            switch scalar {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            case "\u{08}": out += "\\b"
            case "\u{0C}": out += "\\f"
            default:
                if scalar.value < 0x20 {
                    out += String(format: "\\u%04x", scalar.value)
                } else {
                    out.unicodeScalars.append(scalar)
                }
            }
        }
        out += "\""
    }

    /// Python's `float.__repr__`: the shortest round-tripping digits, fixed notation for decimal exponents
    /// in [-4, 16), otherwise `d.ddde+XX` with at least two exponent digits; always a `.0` on integers.
    public static func floatRepr(_ d: Double) -> String {
        if d.isNaN { return "NaN" }
        if d.isInfinite { return d < 0 ? "-Infinity" : "Infinity" }
        if d == 0 { return d.sign == .minus ? "-0.0" : "0.0" }
        // Swift's description gives the same shortest digits; re-lay them out with Python's rules.
        var text = "\(abs(d))"
        var exponent = 0
        if let e = text.firstIndex(where: { $0 == "e" || $0 == "E" }) {
            exponent = Int(text[text.index(after: e)...])!
            text = String(text[..<e])
        }
        var digits = text.replacingOccurrences(of: ".", with: "")
        let point = (text.firstIndex(of: ".").map { text.distance(from: text.startIndex, to: $0) } ?? text.count)
        var decimalExponent = point - 1 + exponent  // exponent of the first digit
        // Strip leading zeros (0.001 -> digits "0001").
        while digits.count > 1, digits.first == "0" { digits.removeFirst(); decimalExponent -= 1 }
        while digits.count > 1, digits.last == "0" { digits.removeLast() }
        let sign = d < 0 ? "-" : ""
        if decimalExponent >= -4, decimalExponent < 16 {
            if decimalExponent < 0 {
                return sign + "0." + String(repeating: "0", count: -decimalExponent - 1) + digits
            }
            if digits.count <= decimalExponent + 1 {
                return sign + digits + String(repeating: "0", count: decimalExponent + 1 - digits.count) + ".0"
            }
            let i = digits.index(digits.startIndex, offsetBy: decimalExponent + 1)
            return sign + digits[..<i] + "." + digits[i...]
        }
        let mantissa = digits.count == 1 ? digits : String(digits.first!) + "." + digits.dropFirst()
        let e = abs(decimalExponent)
        return sign + mantissa + "e" + (decimalExponent < 0 ? "-" : "+") + (e < 10 ? "0" : "") + String(e)
    }
}

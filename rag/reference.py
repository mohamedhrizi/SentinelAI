"""Reference mapping: NSL-KDD attack label -> ATT&CK techniques an analyst would accept.

Author-defined (by reading each technique description), NOT an official MITRE mapping. Used only
to *evaluate* retrieval and investigations; it is never shown to the LLM. A prediction matches if
it equals a listed ID or is a sub-technique of one (T1498.001 matches T1498).
Labels whose mapping is too ambiguous (e.g. spy, xlock, xsnoop) are deliberately left out.
"""

REFERENCE = {
    # DoS: floods / resource exhaustion
    "neptune": ["T1498", "T1499"],        # SYN flood
    "smurf": ["T1498"],                   # ICMP reflection/amplification flood
    "pod": ["T1499", "T1498"],            # ping of death
    "teardrop": ["T1499", "T1498"],       # overlapping IP fragments
    "land": ["T1499", "T1498"],
    "back": ["T1499"],                    # Apache DoS via crafted URLs
    "apache2": ["T1499"],
    "processtable": ["T1499"],
    "mailbomb": ["T1499", "T1498"],
    "udpstorm": ["T1498", "T1499"],
    # Probe: scanning / discovery
    "portsweep": ["T1046", "T1595"],
    "nmap": ["T1046", "T1595"],
    "satan": ["T1046", "T1595"],
    "saint": ["T1046", "T1595"],
    "mscan": ["T1046", "T1595"],
    "ipsweep": ["T1018", "T1595", "T1046"],
    # R2L: remote access
    "guess_passwd": ["T1110"],
    "snmpguess": ["T1110"],
    "ftp_write": ["T1105", "T1078"],
    "warezmaster": ["T1105"],
    "warezclient": ["T1105"],
    "imap": ["T1190", "T1210"],
    "phf": ["T1190"],
    "named": ["T1190", "T1210"],
    "sendmail": ["T1190", "T1210"],
    "multihop": ["T1021", "T1078"],
    "httptunnel": ["T1572", "T1071"],
    "snmpgetattack": ["T1602", "T1078"],
    "worm": ["T1210"],
    # U2R: privilege escalation
    "buffer_overflow": ["T1068"],
    "loadmodule": ["T1068"],
    "perl": ["T1068"],
    "rootkit": ["T1014", "T1068"],
    "ps": ["T1068"],
    "xterm": ["T1068"],
    "sqlattack": ["T1190"],
}


def matches(predicted_id: str, label: str) -> bool:
    return any(predicted_id == ref or predicted_id.startswith(ref + ".") for ref in REFERENCE.get(label, []))

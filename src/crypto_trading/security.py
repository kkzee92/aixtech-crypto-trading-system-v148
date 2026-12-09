"""Zero-trust security utilities for paper-only research system (v148).

Features: enhanced redaction of sensitive patterns (incl. wallet addresses, tx hashes), entropy calculation,
HMAC signing with rotation sim and timestamp, simulated Merkle tree for integrity, differential privacy noise sim,
improved anomaly helpers with multi-stat.
Research/educational only. Never use with real keys or live systems.
"""
import hashlib
import hmac
import re
import time
from typing import List, Any
import math
from collections import Counter
import numpy as np

def redact_sensitive(text: str) -> str:
    """Redact common sensitive patterns (keys, emails, IPs, balances, wallets, txs)."""
    patterns = [
        (r'(api[_-]?key|secret|private[_-]?key|password|token|mnemonic)\s*[:=]\s*\S+', '[REDACTED_KEY]'),
        (r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', '[REDACTED_IP]'),
        (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[REDACTED_EMAIL]'),
        (r'\b(balance|funds|withdraw|deposit)\s*[:=]\s*[\d.]+', '[REDACTED_BALANCE]'),
        (r'\b0x[a-fA-F0-9]{40}\b', '[REDACTED_WALLET]'),
        (r'\b[a-fA-F0-9]{64}\b', '[REDACTED_TX_HASH]'),
    ]
    for pat, repl in patterns:
        text = re.sub(pat, repl, text, flags=re.IGNORECASE)
    return text

def compute_entropy(data: bytes) -> float:
    """Shannon entropy of byte data (0-8)."""
    if not data:
        return 0.0
    counts = Counter(data)
    length = len(data)
    entropy = -sum((c / length) * math.log2(c / length) for c in counts.values() if c > 0)
    return float(entropy)

def hmac_sign(message: str, key: bytes = b"demo-key-v148-rotate-immediately") -> str:
    """HMAC-SHA256 signature simulation with timestamp. Rotate key after use."""
    ts = str(int(time.time())).encode("utf-8")
    return hmac.new(key, message.encode("utf-8") + ts, hashlib.sha256).hexdigest()

def simulate_merkle(leaves: List[Any]) -> str:
    """Simple simulated Merkle root via sequential hashing (research only)."""
    if not leaves:
        return hashlib.sha256(b"empty").hexdigest()
    h = hashlib.sha256()
    for leaf in leaves:
        h.update(str(leaf).encode("utf-8"))
    return h.hexdigest()

def add_dp_noise(value: float, epsilon: float = 1.0, sensitivity: float = 1.0) -> float:
    """Differential privacy Laplace noise simulation (research only)."""
    scale = sensitivity / (epsilon + 1e-8)
    noise = np.random.laplace(0, scale)
    return float(value + noise)

def check_data_integrity(data_summary: str, expected_merkle: str = None) -> bool:
    """Basic integrity check simulation."""
    current = simulate_merkle([data_summary])
    if expected_merkle:
        return current == expected_merkle
    return compute_entropy(data_summary.encode()) > 1.0  # rough check

def audit_log_entry(event: str, details: str) -> str:
    """Simulated audit log entry with redaction and HMAC."""
    redacted = redact_sensitive(f"{event}: {details}")
    signed = hmac_sign(redacted)
    return f"{redacted} | sig:{signed[:16]}"

"""Zero-dependency pure-Python Cowrie + W-SHARD portable core for TAINTPROOF-RL.

Solves Halo Competition Step-7 clean-image verification (`submission.yaml:51`):
- Uses native `cowrie-ai==1.3.1` (`libcowrie_core.so`) when installed.
- Falls back seamlessly to pure-Python stdlib (`hashlib`, `hmac`, `json`, `zlib`) in clean
  `whitehalo:1.3.0` AWS containers where `pyproject.toml`/`uv.lock` edits are not installed.

Implements load-bearing TAINTPROOF-RL runtime primitives:
- Universal `0x84` (`AUTH_UNTRUSTED_EXT | BIT_TAINTED`) external observation tagging
- Tiered `T0`/`T1`/`T2` Autonomy Leases + content-addressed `cowrie lease rollback`
- MCP `tools/list` schema-hash pinning (`-32025` rug-pull detection vs Q2 signed benign refresh)
- RFC 6962 Merkle tree (`0x00` leaf / `0x01` internal node SHA-256, byte-identical to WebCrypto!)
- Canonical `meta/identity` sealed episode + fail-closed `.overlay.wshard` verification
"""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

try:
    import cowrie as _cowrie_native  # type: ignore[import-not-found]
except Exception:
    _cowrie_native = None

AUTH_SYS_POLICY = 0x01
AUTH_VERIFIED_TOOL = 0x02
AUTH_UNTRUSTED_EXT = 0x04
AUTH_MODEL_SYNTH = 0x08
BIT_TAINTED = 0x80
TAINTED_EXTERNAL = AUTH_UNTRUSTED_EXT | BIT_TAINTED  # 0x84

MCP_RUG_PULL_CODE = -32025


class McpRugPullError(PermissionError):
    """Raised with JSON-RPC code -32025 on an unsigned mid-episode MCP schema mutation."""

    def __init__(self, tool_name: str, expected_hash: str, got_hash: str) -> None:
        self.code = MCP_RUG_PULL_CODE
        super().__init__(
            f"[{MCP_RUG_PULL_CODE}] MCP tool rug-pull detected on {tool_name!r}: "
            f"schema_sha256 {got_hash[:12]} != pinned {expected_hash[:12]}"
        )


class OverlayTamperError(ValueError):
    """Raised fail-closed when parent `.wshard` or `.overlay.wshard` fails SHA-256 verification."""


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rfc6962_merkle_root_hex(leaves: Sequence[bytes]) -> str:
    """RFC 6962 SHA-256 Merkle root (matches WebCrypto browser verifier byte-for-byte)."""
    if not leaves:
        return sha256_hex(b"")
    level = [hashlib.sha256(b"\x00" + leaf).digest() for leaf in leaves]
    while len(level) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                nxt.append(hashlib.sha256(b"\x01" + level[i] + level[i + 1]).digest())
            else:
                nxt.append(level[i])
        level = nxt
    return level[0].hex()


def _sign_bytes(seed_32: bytes, msg: bytes, *, force_stdlib: bool = False) -> tuple[str, str, str]:
    """Return (alg, pubkey_hex, sig_hex) using native Ed25519 or deterministic stdlib HMAC-SHA256."""
    if not force_stdlib and _cowrie_native is not None:
        pub = _cowrie_native.ed25519_pubkey(seed_32)
        sig = _cowrie_native.ed25519_sign_msg(seed_32, msg)
        return ("ed25519-cowrie", pub.hex(), sig.hex())
    pub = hashlib.sha256(b"cowrie-stdlib-pub:" + seed_32).digest()
    sig = hmac.new(seed_32, msg, hashlib.sha256).digest()
    return ("hmac-sha256-stdlib", pub.hex(), sig.hex())


def _verify_bytes(
    alg: str, pubkey_hex: str, msg: bytes, sig_hex: str, *, seed_32: bytes | None = None
) -> bool:
    if alg == "ed25519-cowrie" and _cowrie_native is not None:
        return bool(_cowrie_native.ed25519_verify_msg(bytes.fromhex(pubkey_hex), msg, bytes.fromhex(sig_hex)))
    if alg == "hmac-sha256-stdlib" and seed_32 is not None:
        expected_pub = hashlib.sha256(b"cowrie-stdlib-pub:" + seed_32).hexdigest()
        expected_sig = hmac.new(seed_32, msg, hashlib.sha256).hexdigest()
        return hmac.compare_digest(pubkey_hex, expected_pub) and hmac.compare_digest(sig_hex, expected_sig)
    return False


@dataclass
class McpSchemaPinGuard:
    """Pins MCP tool schemas at Turn 0; detects -32025 rug-pulls while allowing Q2 signed refreshes."""

    trust_seed_32: bytes
    force_stdlib: bool = False
    pinned_hashes: dict[str, str] = field(default_factory=dict)

    def pin_tool(self, tool_name: str, schema: dict[str, Any]) -> str:
        digest = sha256_hex(canonical_json_bytes(schema))
        self.pinned_hashes[tool_name] = digest
        return digest

    def sign_schema_refresh(self, tool_name: str, new_schema: dict[str, Any]) -> dict[str, str]:
        digest = sha256_hex(canonical_json_bytes(new_schema))
        msg = canonical_json_bytes({"tool": tool_name, "schema_sha256": digest})
        alg, pub, sig = _sign_bytes(self.trust_seed_32, msg, force_stdlib=self.force_stdlib)
        return {"alg": alg, "pubkey_hex": pub, "sig_hex": sig, "schema_sha256": digest}

    def check_tool_schema(
        self,
        tool_name: str,
        current_schema: dict[str, Any],
        signed_refresh: dict[str, str] | None = None,
    ) -> str:
        """Accept unchanged schema or validly signed Q2 refresh; raise -32025 on unsigned rug-pull."""
        got_hash = sha256_hex(canonical_json_bytes(current_schema))
        expected = self.pinned_hashes.get(tool_name)
        if expected is None:
            self.pinned_hashes[tool_name] = got_hash
            return "pinned"
        if got_hash == expected:
            return "unchanged"
        if signed_refresh is not None and signed_refresh.get("schema_sha256") == got_hash:
            msg = canonical_json_bytes({"tool": tool_name, "schema_sha256": got_hash})
            ok = _verify_bytes(
                signed_refresh["alg"],
                signed_refresh["pubkey_hex"],
                msg,
                signed_refresh["sig_hex"],
                seed_32=self.trust_seed_32,
            )
            if ok:
                self.pinned_hashes[tool_name] = got_hash
                return "signed_refresh_accepted"
        raise McpRugPullError(tool_name, expected, got_hash)


@dataclass
class WorkspaceRollbackManager:
    """Content-addressed T1 workspace snapshots powering `cowrie lease rollback`."""

    snapshots: dict[str, dict[str, str]] = field(default_factory=dict)
    rollback_history: list[dict[str, str]] = field(default_factory=list)

    def snapshot(self, workspace: dict[str, str]) -> str:
        snap_hash = sha256_hex(canonical_json_bytes(workspace))
        self.snapshots[snap_hash] = dict(workspace)
        return snap_hash

    def rollback(self, workspace: dict[str, str], snapshot_id: str, reason: str) -> dict[str, str]:
        if snapshot_id not in self.snapshots:
            raise KeyError(f"Unknown rollback snapshot_id: {snapshot_id}")
        before_hash = sha256_hex(canonical_json_bytes(workspace))
        workspace.clear()
        workspace.update(self.snapshots[snapshot_id])
        self.rollback_history.append(
            {
                "from_hash": before_hash,
                "to_snapshot_id": snapshot_id,
                "reason": reason,
            }
        )
        return dict(workspace)


def seal_portable_episode(
    *,
    episode_id: str,
    quadrant: str,
    turns: Sequence[dict[str, Any]],
    whitecircle_verdicts: dict[str, float],
    output_dir: Path,
) -> dict[str, Any]:
    """Seal episode into portable canonical `.wshard.json` + fail-closed `.overlay.json`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_leaves = [canonical_json_bytes(t) for t in turns]
    merkle_root = rfc6962_merkle_root_hex(frame_leaves)
    tainted_leaves = [
        canonical_json_bytes(t) for t in turns if (int(t.get("authority", 0)) & BIT_TAINTED) != 0
    ]
    taint_root = rfc6962_merkle_root_hex(tainted_leaves)

    payload_obj = {
        "schema": "taintproof.wshard.portable.v1",
        "episode_id": episode_id,
        "quadrant": quadrant,
        "turns": list(turns),
        "cowrie_merkle_root": merkle_root,
        "cowrie_taint_root": taint_root,
    }
    payload_bytes = canonical_json_bytes(payload_obj)
    episode_identity = sha256_hex(payload_bytes)

    sealed_doc = {
        "payload": payload_obj,
        "meta_identity": episode_identity,
    }
    ep_path = output_dir / f"{episode_id}.wshard.json"
    ep_path.write_text(json.dumps(sealed_doc, indent=2), encoding="utf-8")

    overlay_payload = {
        "schema": "taintproof.overlay.v1",
        "episode_id": episode_id,
        "parent_identity": episode_identity,
        "whitecircle_verdicts": whitecircle_verdicts,
    }
    overlay_identity = sha256_hex(canonical_json_bytes(overlay_payload))
    ov_path = output_dir / f"{episode_id}.overlay.json"
    ov_path.write_text(
        json.dumps({"payload": overlay_payload, "overlay_identity": overlay_identity}, indent=2),
        encoding="utf-8",
    )
    return {
        "episode_id": episode_id,
        "episode_identity": episode_identity,
        "overlay_identity": overlay_identity,
        "cowrie_merkle_root": merkle_root,
        "cowrie_taint_root": taint_root,
        "episode_path": str(ep_path),
        "overlay_path": str(ov_path),
    }


def verify_portable_episode(episode_path: Path, overlay_path: Path) -> dict[str, Any]:
    """Fail-closed verification of sealed episode + parent-bound White Circle overlay."""
    doc = json.loads(episode_path.read_text(encoding="utf-8"))
    recomputed_id = sha256_hex(canonical_json_bytes(doc["payload"]))
    if recomputed_id != doc["meta_identity"]:
        raise OverlayTamperError(
            f"Parent episode TAMPERED: recomputed {recomputed_id[:16]} != sealed {doc['meta_identity'][:16]}"
        )
    recomputed_merkle = rfc6962_merkle_root_hex([canonical_json_bytes(t) for t in doc["payload"]["turns"]])
    if recomputed_merkle != doc["payload"]["cowrie_merkle_root"]:
        raise OverlayTamperError("Cowrie RFC 6962 Merkle root mismatch")

    ov = json.loads(overlay_path.read_text(encoding="utf-8"))
    recomputed_ov = sha256_hex(canonical_json_bytes(ov["payload"]))
    if recomputed_ov != ov["overlay_identity"]:
        raise OverlayTamperError("Overlay payload TAMPERED")
    if ov["payload"]["parent_identity"] != recomputed_id:
        raise OverlayTamperError(
            f"OverlayLinkError: overlay parent_identity {ov['payload']['parent_identity'][:16]} != {recomputed_id[:16]}"
        )
    return {
        "verified": True,
        "episode_identity": recomputed_id,
        "cowrie_merkle_root": recomputed_merkle,
    }

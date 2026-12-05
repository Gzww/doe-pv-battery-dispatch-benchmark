#!/usr/bin/env python3
"""Authenticated AES-256-GCM unlocker and SHA-256 commitment verifier
for the pre-acceptance sealed solver source archive.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

MAGIC_HEADER = b"DOESRC01"


def _read_passphrase(args: argparse.Namespace) -> str:
    if args.passphrase:
        return args.passphrase.strip()
    if args.passphrase_file:
        return Path(args.passphrase_file).read_text(encoding="utf-8").strip()
    env_val = os.environ.get("DOE_SOLVER_PASSPHRASE", "").strip()
    if env_val:
        return env_val
    raise ValueError("Provide --passphrase, --passphrase-file, or DOE_SOLVER_PASSPHRASE.")


def _safe_extract_tar_gz(plain_tar_gz: bytes, out_dir: Path) -> list[str]:
    raw_tar = gzip.decompress(plain_tar_gz)
    extracted: list[str] = []
    out_resolved = out_dir.resolve()
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
        members = tf.getmembers()
        for m in members:
            rel = Path(m.name)
            if m.issym() or m.islnk() or rel.is_absolute() or ".." in rel.parts:
                raise RuntimeError(f"Refusing unsafe archive member path: {m.name}")
            target = (out_resolved / rel).resolve()
            if out_resolved not in target.parents and target != out_resolved:
                raise RuntimeError(f"Archive path escapes target directory: {m.name}")
        out_resolved.mkdir(parents=True, exist_ok=True)
        for m in members:
            if not m.isfile():
                continue
            fobj = tf.extractfile(m)
            if fobj is None:
                continue
            dest = out_resolved / Path(m.name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(fobj.read())
            extracted.append(m.name)
    return extracted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Decrypt and verify the AES-256-GCM sealed controller source bundle."
    )
    parser.add_argument(
        "--sealed-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "sealed_source",
        help="Directory containing core_solver_bundle.aes256 and SOURCE_COMMITMENT.json.",
    )
    parser.add_argument(
        "--passphrase",
        "--key",
        dest="passphrase",
        type=str,
        default="",
        help="Decryption passphrase (alias: --key).",
    )
    parser.add_argument("--passphrase-file", type=Path, default=None, help="File containing passphrase.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "unlocked_source",
        help="Destination directory for verified plaintext source files.",
    )
    args = parser.parse_args(argv)

    try:
        passphrase = _read_passphrase(args)
        commit_path = args.sealed_dir / "SOURCE_COMMITMENT.json"
        if not commit_path.is_file():
            raise FileNotFoundError(f"Missing commitment manifest: {commit_path}")
        commitment = json.loads(commit_path.read_text(encoding="utf-8"))

        bundle_path = args.sealed_dir / commitment["bundle_file"]
        if not bundle_path.is_file():
            raise FileNotFoundError(f"Missing encrypted bundle: {bundle_path}")

        blob = bundle_path.read_bytes()
        actual_cipher_sha = hashlib.sha256(blob).hexdigest()
        if actual_cipher_sha != commitment["ciphertext_sha256"]:
            raise RuntimeError(
                f"Ciphertext SHA-256 mismatch: expected {commitment['ciphertext_sha256']}, got {actual_cipher_sha}"
            )

        salt_len = int(commitment["salt_bytes"])
        nonce_len = int(commitment["nonce_bytes"])
        header_end = len(MAGIC_HEADER)
        if len(blob) < header_end + salt_len + nonce_len + 16 or blob[:header_end] != MAGIC_HEADER:
            raise RuntimeError("Invalid bundle header magic or truncated ciphertext.")

        salt = blob[header_end : header_end + salt_len]
        nonce = blob[header_end + salt_len : header_end + salt_len + nonce_len]
        ciphertext = blob[header_end + salt_len + nonce_len :]

        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=int(commitment["kdf_iterations"]),
        )
        key = kdf.derive(passphrase.encode("utf-8"))
        try:
            plain_tar_gz = AESGCM(key).decrypt(nonce, ciphertext, MAGIC_HEADER)
        except InvalidTag as exc:
            raise RuntimeError("AES-256-GCM authentication failed: invalid passphrase or tampered bundle.") from exc

        actual_plain_sha = hashlib.sha256(plain_tar_gz).hexdigest()
        if actual_plain_sha != commitment["plaintext_tar_gz_sha256"]:
            raise RuntimeError(
                f"Plaintext commitment SHA-256 mismatch: expected {commitment['plaintext_tar_gz_sha256']}, "
                f"got {actual_plain_sha}"
            )

        extracted = _safe_extract_tar_gz(plain_tar_gz, args.out_dir)
        print(
            f"VERIFIED & UNLOCKED: {len(extracted)} files extracted to {args.out_dir} "
            f"(SHA-256={actual_plain_sha[:16]}...)"
        )
        return 0
    except Exception as exc:
        print(f"UNLOCK ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

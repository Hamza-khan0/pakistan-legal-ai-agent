"""Encryption at rest for the reviewer's trial workspace.

A random AES-256 key encrypts every case, document, research checkpoint and feedback note the reviewer
leaves on this PC. Windows DPAPI wraps that key for the host's Windows account, so the files are
unreadable to other accounts, to someone who copies the folder or a backup elsewhere, and to anyone
holding the disk without the account password. Anything running as the host's own account can still
read them. Deleting key.dpapi makes every copy of the trial data unrecoverable.
"""
import base64
import ctypes
import os
import secrets
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

KEY_FILE = "key.dpapi"
MAGIC = b"DV1"
ENTROPY = b"Daftar private lawyer trial"
# Files that would be unreadable if a new key were issued over them.
SEALED = ("workspace", "runs.sqlite", "feedback.jsonl")


class _Blob(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("data", ctypes.c_void_p)]


def _dpapi(data, protect):
    if os.name != "nt":
        raise RuntimeError("The trial key is protected by Windows DPAPI and needs Windows.")
    from ctypes import wintypes
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    source_buffer = ctypes.create_string_buffer(data, len(data))
    entropy_buffer = ctypes.create_string_buffer(ENTROPY, len(ENTROPY))
    source = _Blob(len(data), ctypes.cast(source_buffer, ctypes.c_void_p))
    entropy = _Blob(len(ENTROPY), ctypes.cast(entropy_buffer, ctypes.c_void_p))
    out = _Blob()
    call = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    call.argtypes = [ctypes.POINTER(_Blob), ctypes.c_void_p, ctypes.POINTER(_Blob), ctypes.c_void_p,
                     ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_Blob)]
    call.restype = wintypes.BOOL
    # CRYPTPROTECT_UI_FORBIDDEN: never prompt, fail instead.
    if not call(ctypes.byref(source), None, ctypes.byref(entropy), None, None, 0x1, ctypes.byref(out)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(out.data, out.size)
    finally:
        kernel32.LocalFree(out.data)


def protect(data):
    return _dpapi(data, True)


def unprotect(data):
    return _dpapi(data, False)


class Vault:
    def __init__(self, root, wrap=protect, unwrap=unprotect):
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        path = root / KEY_FILE
        if path.exists():
            try:
                key = unwrap(path.read_bytes())
            except Exception:
                raise RuntimeError("The trial key cannot be opened from this Windows account.") from None
        else:
            if any((root / name).exists() for name in SEALED):
                raise RuntimeError("Saved trial data exists without its key. Erase the trial folder before "
                                   "starting a new trial.")
            key = secrets.token_bytes(32)
            temporary = root / (KEY_FILE + ".new")
            temporary.write_bytes(wrap(key))
            temporary.replace(path)
        if len(key) != 32:
            raise RuntimeError("The trial key is damaged.")
        self._aead = AESGCM(key)

    def seal(self, data, purpose):
        nonce = secrets.token_bytes(12)
        return MAGIC + nonce + self._aead.encrypt(nonce, data, purpose)

    def open(self, blob, purpose):
        if not blob.startswith(MAGIC):
            raise ValueError("Unencrypted or unknown trial data")
        return self._aead.decrypt(blob[3:15], blob[15:], purpose)

    def seal_text(self, text, purpose):
        return base64.b64encode(self.seal(text.encode("utf-8"), purpose)).decode("ascii")

    def open_text(self, text, purpose):
        return self.open(base64.b64decode(text), purpose).decode("utf-8")

    def serde(self):
        """A LangGraph serializer that encrypts every checkpoint and pending write."""
        from langgraph.checkpoint.serde.base import CipherProtocol
        from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
        vault = self

        class Cipher(CipherProtocol):
            def encrypt(self, plaintext):
                return "aesgcm", vault.seal(plaintext, b"checkpoint")

            def decrypt(self, name, ciphertext):
                if name != "aesgcm":
                    raise ValueError("Unexpected checkpoint cipher")
                return vault.open(ciphertext, b"checkpoint")

        return EncryptedSerializer(Cipher())

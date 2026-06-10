import os
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

class ShardEncryptor:

    NONCE_SIZE = 12

    def __init__(self, key: bytes, enabled: bool = True):
        assert len(key) == 32, "Key must be 256 bits"
        self._aesgcm = AESGCM(key)
        self.enabled = enabled

    def encrypt(self, plaintext: bytes) -> bytes:
        if not self.enabled:
            return plaintext
        nonce = os.urandom(self.NONCE_SIZE)
        ciphertext = self._aesgcm.encrypt(nonce, plaintext, None)
        return nonce + ciphertext

    def decrypt(self, data: bytes) -> bytes:
        if not self.enabled:
            return data
        nonce = data[:self.NONCE_SIZE]
        ciphertext = data[self.NONCE_SIZE:]
        return self._aesgcm.decrypt(nonce, ciphertext, None)

import base64
import logging
from getpass import getpass

from Crypto.Cipher import AES, DES
from Crypto.Random import get_random_bytes
from Crypto.Protocol.KDF import PBKDF2
from Crypto.Util.Padding import pad, unpad

# =========================
# Config
# =========================
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

SALT_SIZE = 16
AES_KEY_SIZE = 32
DES_KEY_SIZE = 8
PBKDF2_ITERATIONS = 100000


# =========================
# Key Derivation
# =========================
def derive_key(password: str, salt: bytes, key_len: int) -> bytes:
    return PBKDF2(password, salt, dkLen=key_len, count=PBKDF2_ITERATIONS)


# =========================
# AES
# =========================
class AESCipher:
    def __init__(self, password: str):
        self.password = password

    def encrypt(self, plaintext: str) -> str:
        salt = get_random_bytes(SALT_SIZE)
        key = derive_key(self.password, salt, AES_KEY_SIZE)

        cipher = AES.new(key, AES.MODE_GCM)
        ciphertext, tag = cipher.encrypt_and_digest(plaintext.encode())

        payload = salt + cipher.nonce + tag + ciphertext
        return base64.b64encode(payload).decode()

    def decrypt(self, encrypted: str) -> str:
        raw = base64.b64decode(encrypted)

        salt = raw[:SALT_SIZE]
        nonce = raw[SALT_SIZE:SALT_SIZE+16]
        tag = raw[SALT_SIZE+16:SALT_SIZE+32]
        ciphertext = raw[SALT_SIZE+32:]

        key = derive_key(self.password, salt, AES_KEY_SIZE)
        cipher = AES.new(key, AES.MODE_GCM, nonce=nonce)

        plaintext = cipher.decrypt_and_verify(ciphertext, tag)
        return plaintext.decode()


# =========================
# DES
# =========================
class DESCipher:
    def __init__(self, key: bytes):
        self.key = key

    def encrypt(self, text: str) -> str:
        cipher = DES.new(self.key, DES.MODE_CBC)
        ciphertext = cipher.encrypt(pad(text.encode(), DES.block_size))
        return base64.b64encode(cipher.iv + ciphertext).decode()

    def decrypt(self, encrypted: str) -> str:
        raw = base64.b64decode(encrypted)
        iv = raw[:8]
        cipher = DES.new(self.key, DES.MODE_CBC, iv)
        plaintext = unpad(cipher.decrypt(raw[8:]), DES.block_size)
        return plaintext.decode()


# =========================
# CLI
# =========================
def main():
    while True:
        print("\n======= Encryption Tool =======")
        print("1) AES")
        print("2) DES")
        print("3) Exit")

        choice = input("Select: ").strip()

        if choice == "3":
            break

        print("\n1) Encrypt")
        print("2) Decrypt")
        op = input("Select: ").strip()

        if op not in ["1", "2"]:
            logging.error("Invalid operation")
            continue

        data = input("\nEnter text: ")

        try:
            # ===== AES =====
            if choice == "1":
                password = getpass("Enter password: ")
                cipher = AESCipher(password)

                if op == "1":
                    result = cipher.encrypt(data)
                else:
                    result = cipher.decrypt(data)

            # ===== DES =====
            elif choice == "2":
                key = input("Enter 8-char key: ").encode()
                if len(key) != DES_KEY_SIZE:
                    logging.error("Key must be 8 chars")
                    continue

                cipher = DESCipher(key)

                if op == "1":
                    result = cipher.encrypt(data)
                else:
                    result = cipher.decrypt(data)

            else:
                logging.error("Invalid choice")
                continue

            print("\n[RESULT]")
            print(result)

        except Exception as e:
            logging.error(str(e))


if __name__ == "__main__":
    main()
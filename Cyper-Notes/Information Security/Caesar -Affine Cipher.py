import string

ALPHABET = string.ascii_uppercase

# -------- Caesar Cipher --------
def caesar_encrypt(text, shift):
    result = ""
    for char in text.upper():
        if char in ALPHABET:
            index = ALPHABET.index(char)
            new_index = (index + shift) % 26
            result += ALPHABET[new_index]
        else:
            result += char
    return result

def caesar_decrypt(text, shift):
    return caesar_encrypt(text, -shift)

# -------- Affine Cipher --------
def mod_inverse(a, m):
    for i in range(1, m):
        if (a * i) % m == 1:
            return i
    return None

def affine_encrypt(text, a, b):
    result = ""
    for char in text.upper():
        if char in ALPHABET:
            x = ALPHABET.index(char)
            encrypted = (a * x + b) % 26
            result += ALPHABET[encrypted]
        else:
            result += char
    return result

def affine_decrypt(text, a, b):
    result = ""
    a_inv = mod_inverse(a, 26)
    for char in text.upper():
        if char in ALPHABET:
            y = ALPHABET.index(char)
            decrypted = (a_inv * (y - b)) % 26
            result += ALPHABET[decrypted]
        else:
            result += char
    return result

# -------- Main Program --------
def main():
    while True:
        print("\n===== Cryptography Program =====")
        print("1 - Caesar Cipher")
        print("2 - Affine Cipher")
        print("3 - Exit")
        algo = input("Choose algorithm: ")

        if algo == "3":
            print("Goodbye!")
            break

        print("\nChoose operation:")
        print("1 - Encrypt")
        print("2 - Decrypt")
        operation = input("Your choice: ")

        text = input("\nEnter text: ")

        if algo == "1":  # Caesar
            shift = int(input("Enter shift value: "))
            if operation == "1":
                result = caesar_encrypt(text, shift)
            else:
                result = caesar_decrypt(text, shift)

        elif algo == "2":  # Affine
            a = int(input("Enter key a: "))
            b = int(input("Enter key b: "))
            if operation == "1":
                result = affine_encrypt(text, a, b)
            else:
                result = affine_decrypt(text, a, b)

        else:
            print("Invalid algorithm choice!")
            continue

        print("\nResult:", result)
        input("\nPress Enter to continue...")

if __name__ == "__main__":
    main()
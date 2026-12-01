"""Create a local CA and HTTPS certificate for Companion's LAN addresses."""
import argparse
from datetime import datetime, timedelta, timezone
import ipaddress
from pathlib import Path
import socket

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID


ROOT = Path(__file__).resolve().parent


def save_key(path, key):
    path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                     serialization.NoEncryption()))


def prepare(directory, addresses):
    directory.mkdir(parents=True, exist_ok=True)
    public = directory / 'public'
    public.mkdir(exist_ok=True)
    now = datetime.now(timezone.utc)
    ca_path, key_path = directory / 'root-ca.pem', directory / 'root-ca.key'
    if ca_path.exists() != key_path.exists():
        raise ValueError('The existing local CA is incomplete')
    if ca_path.exists():
        ca = x509.load_pem_x509_certificate(ca_path.read_bytes())
        ca_key = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
        if ca.public_key().public_numbers() != ca_key.public_key().public_numbers():
            raise ValueError('The local CA certificate and key do not match')
        if ca.not_valid_after_utc <= now + timedelta(days=30):
            raise ValueError('The local CA needs renewal')
    else:
        ca_key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'PocketMemory Local CA')])
        ca = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
              .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
              .not_valid_before(now - timedelta(minutes=5)).not_valid_after(now + timedelta(days=1825))
              .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
              .add_extension(x509.KeyUsage(digital_signature=False, content_commitment=False,
                                          key_encipherment=False, data_encipherment=False,
                                          key_agreement=False, key_cert_sign=True, crl_sign=True,
                                          encipher_only=None, decipher_only=None), critical=True)
              .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
              .sign(ca_key, hashes.SHA256()))
        save_key(key_path, ca_key)
        ca_path.write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    names = [x509.DNSName('localhost'), x509.DNSName(socket.gethostname())]
    names.extend(x509.IPAddress(ipaddress.ip_address(address)) for address in sorted(set(addresses)))
    leaf_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    leaf = (x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'PocketMemory Companion')]))
            .issuer_name(ca.subject).public_key(leaf_key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5)).not_valid_after(min(now + timedelta(days=365), ca.not_valid_after_utc))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.SubjectAlternativeName(names), critical=False)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .add_extension(x509.KeyUsage(digital_signature=True, content_commitment=False,
                                        key_encipherment=True, data_encipherment=False,
                                        key_agreement=False, key_cert_sign=False, crl_sign=False,
                                        encipher_only=None, decipher_only=None), critical=True)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .sign(ca_key, hashes.SHA256()))
    save_key(directory / 'server.key', leaf_key)
    (directory / 'server.pem').write_bytes(leaf.public_bytes(serialization.Encoding.PEM)
                                         + ca.public_bytes(serialization.Encoding.PEM))
    (public / 'pocketmemory-ca.cer').write_bytes(ca.public_bytes(serialization.Encoding.DER))
    print('HTTPS certificate created for ' + ', '.join(sorted(set(addresses))))
    print('Local CA SHA-256 fingerprint: ' + ca.fingerprint(hashes.SHA256()).hex(':').upper())
    print('Only share public/pocketmemory-ca.cer with your iPhone.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=ROOT / 'runtime' / 'tls')
    parser.add_argument('--ip', action='append', default=[])
    args = parser.parse_args()
    addresses = ['127.0.0.1', '::1', *args.ip]
    addresses.extend(item[4][0] for item in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
    prepare(args.directory, addresses)

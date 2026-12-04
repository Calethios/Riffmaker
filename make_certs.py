import ssl
pems = []
for store in ("ROOT", "CA"):
    for cert, enc, trust in ssl.enum_certificates(store):
        if enc == "x509_asn":
            pems.append(ssl.DER_cert_to_PEM_cert(cert))
open("windows_certs.pem", "w").write("".join(pems))
print(len(pems), "certs written")

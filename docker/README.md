# Extra root certificates (optional)

If HTTPS inside Docker fails with `CERTIFICATE_VERIFY_FAILED` because an antivirus or corporate proxy
inspects TLS, export its **public** root certificate as PEM into this folder as `<name>.crt`.
The Dockerfile installs every `*.crt` here into the image trust store; verification stays on.
`*.crt` files are git-ignored (machine-specific). With no files here the step is a no-op.

Windows (PowerShell), example for AVG:
```powershell
$c = Get-ChildItem Cert:\LocalMachine\Root | ? Subject -match 'AVG' | Select -First 1
"-----BEGIN CERTIFICATE-----`n" + [Convert]::ToBase64String($c.RawData,'InsertLineBreaks') + "`n-----END CERTIFICATE-----" |
  Set-Content -Encoding ascii docker\certs\avg-root.crt
```

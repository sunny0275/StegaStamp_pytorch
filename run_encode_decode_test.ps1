# Run encode then decode test (run after training completes).
# Uses saved_models/encoder.pth and decoder.pth. GPU if available.

$ErrorActionPreference = "Stop"
$StegaDir = $PSScriptRoot
$ImagesDir = (Resolve-Path (Join-Path $StegaDir "..\docs\llm-test-samples\images") -ErrorAction SilentlyContinue).Path 2>$null
if (-not $ImagesDir) { $ImagesDir = Join-Path $StegaDir "..\docs\llm-test-samples\images" }
$EncoderPath = Join-Path $StegaDir "saved_models\encoder.pth"
$DecoderPath = Join-Path $StegaDir "saved_models\decoder.pth"
$TestOutDir = Join-Path $StegaDir "test_encoded"

if (-not (Test-Path $EncoderPath)) { Write-Host "Not found: $EncoderPath (run training first)"; exit 1 }
if (-not (Test-Path $DecoderPath)) { Write-Host "Not found: $DecoderPath (run training first)"; exit 1 }
if (-not (Test-Path $ImagesDir)) { Write-Host "Not found: $ImagesDir"; exit 1 }

$py = if (Test-Path (Join-Path $StegaDir ".venv\Scripts\python.exe")) { Join-Path $StegaDir ".venv\Scripts\python.exe" } else { "python" }
Push-Location $StegaDir
try {
    if (-not (Test-Path $TestOutDir)) { New-Item -ItemType Directory -Path $TestOutDir | Out-Null }
    $firstImg = (Get-ChildItem $ImagesDir -Filter "*.png" | Select-Object -First 1).FullName
    Write-Host "Encode: $firstImg -> $TestOutDir (secret: DocTest)"
    & $py encode_image.py $EncoderPath --image $firstImg --save_dir $TestOutDir --secret "DocTest"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $baseName = [System.IO.Path]::GetFileNameWithoutExtension($firstImg)
    $encodedPath = Join-Path $TestOutDir "${baseName}_hidden.png"
    if (-not (Test-Path $encodedPath)) { $encodedPath = (Get-ChildItem $TestOutDir -Filter "*_hidden.png" | Select-Object -First 1).FullName }
    Write-Host "Decode: $encodedPath"
    & $py decode_image.py $DecoderPath --image $encodedPath
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "Done. Encoded image: $encodedPath"
} finally { Pop-Location }

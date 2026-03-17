# Run training on document images then encode/decode test.
# Execute from repo root or StegaStamp_pytorch. Uses GPU if available.

$ErrorActionPreference = "Stop"
$StegaDir = Join-Path $PSScriptRoot "."
$ImagesDir = (Resolve-Path (Join-Path $StegaDir "..\docs\llm-test-samples\images") -ErrorAction SilentlyContinue).Path 2>$null
if (-not $ImagesDir -or -not (Test-Path $ImagesDir)) {
    $ImagesDir = Join-Path $StegaDir "..\docs\llm-test-samples\images"
}
$ImageCount = 0
if (Test-Path $ImagesDir) {
    $ImageCount = (Get-ChildItem $ImagesDir -Filter "*.png" -ErrorAction SilentlyContinue).Count
}
Write-Host "Document images folder: $ImagesDir (PNG count: $ImageCount)"
if ($ImageCount -eq 0) {
    Write-Host "No PNG images found. Run from docs/llm-test-samples: generate_random_samples.py then batch_md_to_image.py"
    exit 1
}

Push-Location $StegaDir
try {
    Write-Host "`n=== Training (GPU if available, 5000 steps) ==="
    python train.py --config cfg/setting_doc_train.yaml
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $EncoderPath = Join-Path $StegaDir "saved_models\encoder.pth"
    $DecoderPath = Join-Path $StegaDir "saved_models\decoder.pth"
    if (-not (Test-Path $EncoderPath) -or -not (Test-Path $DecoderPath)) {
        Write-Host "Models not found at saved_models/"
        exit 1
    }

    $TestOutDir = Join-Path $StegaDir "test_encoded"
    if (-not (Test-Path $TestOutDir)) { New-Item -ItemType Directory -Path $TestOutDir | Out-Null }
    $FirstImage = (Get-ChildItem $ImagesDir -Filter "*.png" | Select-Object -First 1).FullName
    Write-Host "`n=== Encode test (first image -> test_encoded/) ==="
    python encode_image.py $EncoderPath --image $FirstImage --save_dir $TestOutDir --secret "DocTest"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $EncodedPath = (Get-ChildItem $TestOutDir -Filter "*_hidden.png" -ErrorAction SilentlyContinue | Select-Object -First 1).FullName
    if (-not $EncodedPath) {
        $EncodedPath = (Get-ChildItem $TestOutDir -Filter "*.png" | Select-Object -First 1).FullName
    }
    Write-Host "`n=== Decode test (encoded image) ==="
    python decode_image.py $DecoderPath --image $EncodedPath
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "`nDone. Encoded image: $EncodedPath"
} finally {
    Pop-Location
}

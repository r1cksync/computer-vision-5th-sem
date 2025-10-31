# PowerShell script to delete files over 100MB in the current folder
# Usage: .\delete_large_files.ps1

$sizeThreshold = 100MB
$currentPath = Get-Location

Write-Host "Scanning for files larger than 100MB in: $currentPath" -ForegroundColor Cyan
Write-Host ""

# Find all files larger than 100MB
$largeFiles = Get-ChildItem -Path $currentPath -File -Recurse -ErrorAction SilentlyContinue | 
    Where-Object { $_.Length -gt $sizeThreshold } |
    Sort-Object Length -Descending

if ($largeFiles.Count -eq 0) {
    Write-Host "No files larger than 100MB found." -ForegroundColor Green
    exit
}

# Display the files that will be deleted
Write-Host "Found $($largeFiles.Count) file(s) larger than 100MB:" -ForegroundColor Yellow
Write-Host ""

$totalSize = 0
foreach ($file in $largeFiles) {
    $sizeMB = [math]::Round($file.Length / 1MB, 2)
    $totalSize += $file.Length
    Write-Host "  $sizeMB MB - $($file.FullName)" -ForegroundColor White
}

$totalSizeMB = [math]::Round($totalSize / 1MB, 2)
Write-Host ""
Write-Host "Total size to be deleted: $totalSizeMB MB" -ForegroundColor Yellow
Write-Host ""

# Confirm deletion
$confirmation = Read-Host "Do you want to delete these files? (yes/no)"

if ($confirmation -eq 'yes' -or $confirmation -eq 'y') {
    Write-Host ""
    Write-Host "Deleting files..." -ForegroundColor Red
    
    foreach ($file in $largeFiles) {
        try {
            Remove-Item -Path $file.FullName -Force
            Write-Host "  Deleted: $($file.Name)" -ForegroundColor Green
        }
        catch {
            Write-Host "  Failed to delete: $($file.Name) - $($_.Exception.Message)" -ForegroundColor Red
        }
    }
    
    Write-Host ""
    Write-Host "Deletion complete!" -ForegroundColor Green
}
else {
    Write-Host ""
    Write-Host "Deletion cancelled." -ForegroundColor Yellow
}

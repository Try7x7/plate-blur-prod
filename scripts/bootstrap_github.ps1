param(
  [string]$Owner = "Try7x7"
)

$ErrorActionPreference = "Stop"

foreach ($repo in @("plate-blur-builder", "plate-blur-prod")) {
  $full = "$Owner/$repo"
  Write-Host "=== Configuring $full ==="
  gh api -X PATCH "repos/$full" `
    -f security_and_analysis[secret_scanning][status]=enabled `
    -f security_and_analysis[secret_scanning_push_protection][status]=enabled `
    -f delete_branch_on_merge=true `
    -f allow_auto_merge=true | Out-Null

  gh api -X PUT "repos/$full/vulnerability-alerts" | Out-Null
  gh api -X PUT "repos/$full/automated-security-fixes" | Out-Null
  gh api -X PUT "repos/$full/private-vulnerability-reporting" | Out-Null
  Write-Host "[OK] Security & merge settings enabled for $full"
}

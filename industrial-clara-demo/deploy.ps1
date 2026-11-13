<#
.SYNOPSIS
    Deploys Industrial CLARA to Azure Container Apps and prints the public URL.

.DESCRIPTION
    Builds the image in Azure (ACR Tasks — no local Docker required), deploys it
    to a Container App with external HTTPS ingress, then grants the app's managed
    identity access to Azure OpenAI so no API key is ever stored in the image.

.EXAMPLE
    .\deploy.ps1 -ResourceGroup rg-clara-demo `
                 -AzureOpenAiResourceId "/subscriptions/<sub>/resourceGroups/<rg>/providers/Microsoft.CognitiveServices/accounts/<name>"
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$ResourceGroup,
    [string]$Location = "eastus",
    [string]$AppName = "clara-demo",
    [string]$EnvironmentName = "clara-env",
    # Azure Container Registry used for the remote (Docker-less) image build.
    # Must be globally unique; defaults to a name derived from the subscription.
    [string]$AcrName,
    [string]$AzureOpenAiEndpoint = "https://ash-sharepoint-integrat-resource.cognitiveservices.azure.com/",
    [string]$AzureOpenAiDeployment = "gpt-4.1",
    # Full ARM resource ID of the Azure OpenAI account. Required for the
    # role assignment that lets the container authenticate without a key.
    [string]$AzureOpenAiResourceId,
    # Gate the public URL behind Entra ID sign-in (recommended for customer demos).
    [switch]$RequireEntraLogin
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

# The ACR log stream relays build output verbatim; az crashes with a
# UnicodeEncodeError on cp1252 consoles the moment a tool prints a glyph like "✓".
$env:PYTHONIOENCODING = "utf-8"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

function Invoke-Az {
    param([string[]]$Arguments)
    # az writes progress/warnings to stderr; with ErrorActionPreference=Stop that
    # would surface as a terminating NativeCommandError, so relax it around the call.
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $output = & az @Arguments 2>&1
    } finally {
        $ErrorActionPreference = $previous
    }
    if ($LASTEXITCODE -ne 0) {
        $output | ForEach-Object { Write-Host $_ }
        throw "az $($Arguments -join ' ') failed with exit code $LASTEXITCODE"
    }
    return ($output | Where-Object { $_ -isnot [System.Management.Automation.ErrorRecord] })
}

Write-Host "==> Checking Azure CLI login" -ForegroundColor Cyan
$account = Invoke-Az @("account", "show", "-o", "json") | ConvertFrom-Json
Write-Host "    Subscription: $($account.name) ($($account.id))"

Write-Host "==> Ensuring extension + providers" -ForegroundColor Cyan
Invoke-Az @("extension", "add", "--name", "containerapp", "--upgrade", "--allow-preview", "true", "--only-show-errors") | Out-Null
foreach ($ns in @("Microsoft.App", "Microsoft.ContainerRegistry", "Microsoft.OperationalInsights")) {
    $state = (Invoke-Az @("provider", "show", "--namespace", $ns, "--query", "registrationState", "-o", "tsv")).Trim()
    if ($state -ne "Registered") {
        Write-Host "    registering $ns ..."
        Invoke-Az @("provider", "register", "--namespace", $ns, "--wait") | Out-Null
    }
}

Write-Host "==> Ensuring resource group '$ResourceGroup'" -ForegroundColor Cyan
Invoke-Az @("group", "create", "--name", $ResourceGroup, "--location", $Location, "-o", "none")

if (-not $AcrName) {
    $AcrName = "claraacr" + $account.id.Replace("-", "").Substring(0, 12)
}

Write-Host "==> Ensuring container registry '$AcrName'" -ForegroundColor Cyan
Invoke-Az @(
    "acr", "create",
    "--name", $AcrName,
    "--resource-group", $ResourceGroup,
    "--location", $Location,
    "--sku", "Basic",
    "--admin-enabled", "true",
    "-o", "none"
)

# ACR Tasks builds the image server-side, so no local Docker daemon is needed.
# The source is staged into a clean temp folder first: the packer used by
# `az acr build` does not reliably honour .dockerignore, and it chokes on files
# held open by a running dev server (node_modules/.bin/esbuild, venv, …).
$imageTag = Get-Date -Format "yyyyMMddHHmmss"
$image = "$AcrName.azurecr.io/${AppName}:$imageTag"
$staging = Join-Path ([System.IO.Path]::GetTempPath()) ("clara-build-" + [guid]::NewGuid().ToString("N").Substring(0, 8))

try {
    Write-Host "==> Staging build context in $staging" -ForegroundColor Cyan
    New-Item -ItemType Directory -Path $staging -Force | Out-Null

    # /R:1 /W:1 — the default is 1,000,000 retries at 30s apart, which turns a
    # single transiently locked file into an indefinite hang.
    # ot_graph_db is excluded: it is locked whenever the local backend is running,
    # and get_knowledge_graph() re-seeds it from FACTORY_DATA when it is missing.
    robocopy "$PSScriptRoot\backend" "$staging\backend" /E /R:1 /W:1 /NFL /NDL /NJH /NJS /NP `
        /XD venv __pycache__ .pytest_cache node_modules ot_graph_db `
        /XF ot_graph_db* | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy failed for backend (exit $LASTEXITCODE)" }

    # public/ is 838 MB locally: v0.10–v0.30 are archived builds only the Vite
    # dev server serves, and the .zip/.blend/etc. are source art, not runtime assets.
    robocopy "$PSScriptRoot\frontend" "$staging\frontend" /E /R:1 /W:1 /NFL /NDL /NJH /NJS /NP `
        /XD node_modules dist coverage test-results playwright-report .playwright-cli v0.10 v0.20 v0.30 `
        /XF *.zip *.blend *.usdc *.mtlx *.tres | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy failed for frontend (exit $LASTEXITCODE)" }

    Copy-Item "$PSScriptRoot\Dockerfile" $staging
    Copy-Item "$PSScriptRoot\.dockerignore" $staging

    Write-Host "==> Building $image in Azure (first build takes a while)" -ForegroundColor Cyan
    Push-Location $staging
    try {
        # --no-logs: az's log streamer crashes with a UnicodeEncodeError on Windows
        # consoles the moment the build prints a non-cp1252 glyph (vite prints "✓").
        Invoke-Az @("acr", "build", "--registry", $AcrName, "--image", "${AppName}:$imageTag", "--file", "Dockerfile", "--no-logs", ".")
    } finally {
        Pop-Location
    }
} finally {
    Remove-Item $staging -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "==> Deploying '$AppName' to Container Apps" -ForegroundColor Cyan
Invoke-Az @(
    "containerapp", "up",
    "--name", $AppName,
    "--resource-group", $ResourceGroup,
    "--location", $Location,
    "--environment", $EnvironmentName,
    "--image", $image,
    "--registry-server", "$AcrName.azurecr.io",
    "--target-port", "8000",
    "--ingress", "external",
    "--env-vars",
    "LLM_PROVIDER=azure",
    "AZURE_OPENAI_ENDPOINT=$AzureOpenAiEndpoint",
    "AZURE_OPENAI_DEPLOYMENT=$AzureOpenAiDeployment"
)

# torch + faiss + the embedding model need real memory; a single replica keeps
# the in-memory session/handover state consistent across requests.
# 4 vCPU / 8 GiB is the per-replica ceiling on the Consumption workload profile.
Write-Host "==> Sizing the app (4 vCPU / 8 GiB, single replica)" -ForegroundColor Cyan
Invoke-Az @(
    "containerapp", "update",
    "--name", $AppName,
    "--resource-group", $ResourceGroup,
    "--cpu", "4.0",
    "--memory", "8.0Gi",
    "--min-replicas", "1",
    "--max-replicas", "1",
    "-o", "none"
)

Write-Host "==> Enabling system-assigned managed identity" -ForegroundColor Cyan
$principalId = (Invoke-Az @(
    "containerapp", "identity", "assign",
    "--name", $AppName,
    "--resource-group", $ResourceGroup,
    "--system-assigned",
    "--query", "principalId", "-o", "tsv"
)).Trim()

if ($AzureOpenAiResourceId) {
    Write-Host "==> Granting 'Cognitive Services OpenAI User' on the Azure OpenAI account" -ForegroundColor Cyan
    Invoke-Az @(
        "role", "assignment", "create",
        "--assignee-object-id", $principalId,
        "--assignee-principal-type", "ServicePrincipal",
        "--role", "Cognitive Services OpenAI User",
        "--scope", $AzureOpenAiResourceId,
        "-o", "none"
    )
} else {
    Write-Warning "No -AzureOpenAiResourceId supplied. Grant the identity ($principalId) the 'Cognitive Services OpenAI User' role on your Azure OpenAI resource, or chat requests will return 401."
}

if ($RequireEntraLogin) {
    Write-Host "==> Enabling Entra ID authentication on the public endpoint" -ForegroundColor Cyan
    Invoke-Az @(
        "containerapp", "auth", "microsoft", "update",
        "--name", $AppName,
        "--resource-group", $ResourceGroup,
        "--tenant-id", $account.tenantId,
        "--yes", "-o", "none"
    )
    Invoke-Az @(
        "containerapp", "auth", "update",
        "--name", $AppName,
        "--resource-group", $ResourceGroup,
        "--action", "RedirectToLoginPage",
        "--redirect-provider", "azureactivedirectory",
        "-o", "none"
    )
}

$fqdn = (Invoke-Az @(
    "containerapp", "show",
    "--name", $AppName,
    "--resource-group", $ResourceGroup,
    "--query", "properties.configuration.ingress.fqdn", "-o", "tsv"
)).Trim()

Write-Host ""
Write-Host "Industrial CLARA is live at: https://$fqdn" -ForegroundColor Green
Write-Host "Health check:               https://$fqdn/health"
Write-Host ""
Write-Host "Logs:   az containerapp logs show -n $AppName -g $ResourceGroup --follow"
Write-Host "Delete: az group delete -n $ResourceGroup --yes --no-wait"

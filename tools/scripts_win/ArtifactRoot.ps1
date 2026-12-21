# Dot-source this file. Resolve-ArsArtifactRoot returns @{ path; source; legacy } for the ARS artifact root
# (environments, runs, launch snapshots, caches). Same order as tools\launch\artifact_root.py, which documents it:
# explicit -ArtifactRoot ("flag") > ARS_ARTIFACT_ROOT of this process ("env:ARS_ARTIFACT_ROOT") >
# untracked tools\launch\artifact-root.local.json ("local-file") > existing "default" of the tracked
# tools\launch\artifact-root.json ("repo-default") > existing "legacy" root ("legacy-fallback", warning).
function Resolve-ArsArtifactRoot([string]$Explicit, [string]$RepoRoot) {
    $launchDir = Join-Path $RepoRoot 'tools\launch'
    $config = [IO.File]::ReadAllText((Join-Path $launchDir 'artifact-root.json'), [Text.Encoding]::UTF8) | ConvertFrom-Json
    $default = if ($config.default) { [Environment]::ExpandEnvironmentVariables([string]$config.default) } else { $null }
    $legacy = if ($config.legacy) { [Environment]::ExpandEnvironmentVariables([string]$config.legacy) } else { $null }
    $localFile = Join-Path $launchDir 'artifact-root.local.json'
    if ($Explicit) { return [ordered]@{ path = $Explicit; source = 'flag'; legacy = $legacy } }
    if ($env:ARS_ARTIFACT_ROOT) { return [ordered]@{ path = $env:ARS_ARTIFACT_ROOT; source = 'env:ARS_ARTIFACT_ROOT'; legacy = $legacy } }
    if (Test-Path -LiteralPath $localFile -PathType Leaf) {
        $local = ([IO.File]::ReadAllText($localFile, [Text.Encoding]::UTF8) | ConvertFrom-Json).artifact_root
        if (-not $local) { throw "$localFile has no artifact_root" }
        return [ordered]@{ path = [Environment]::ExpandEnvironmentVariables([string]$local); source = 'local-file'; legacy = $legacy }
    }
    if ($default -and (Test-Path -LiteralPath $default -PathType Container)) { return [ordered]@{ path = $default; source = 'repo-default'; legacy = $legacy } }
    if ($legacy -and (Test-Path -LiteralPath $legacy -PathType Container)) {
        Write-Warning ("The default artifact root $default does not exist; using the legacy root $legacy. " +
            'Build the main environment (python tools\env\provision_env.py build) or choose a root with -ArtifactRoot.')
        return [ordered]@{ path = $legacy; source = 'legacy-fallback'; legacy = $legacy }
    }
    throw ("No ARS artifact root: neither the default $default nor the legacy $legacy exists. Create it with " +
        "python tools\env\provision_env.py build, or pass -ArtifactRoot, set ARS_ARTIFACT_ROOT for this process, " +
        "or write {""artifact_root"": ""/path/to/artifacts""} to $localFile")
}

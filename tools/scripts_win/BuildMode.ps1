# Dot-source this file. Resolve-ArsBuildMode decides whether Start-Editor runs in build mode and which kernel cache
# switches that gives.
#
# Build mode is the detection agent_terminal routes._agent_cwd uses for the agent's .agent\ folder: the Agent CLI
# panel is on (ARS_AGENT_TERMINAL=1), ARS_AGENT_TERMINAL_CWD is not set, and the scene file sits at the root of a Git
# repository other than this checkout. In build mode -SharedKernelCache and -PrewarmAfterPrepare default to on, so a
# scene edit's candidate worker finds the shapes it adds already compiled. -NoBuildModeKernelCache keeps both at their
# usual default (off). Otherwise the caller's choice wins: -SharedKernelCache[:$false], -PrewarmAfterPrepare[:$false]
# (:$false only from a PowerShell prompt; powershell -File cannot pass it), or ARS_SHARED_KERNEL_CACHE=0/1 in the
# caller's environment (which ars_runtime.py reads; prewarm then follows the shared cache). Other launches, and
# -UseInstalledPackage, are unchanged.
#
# Returns @{ build_mode; shared; prewarm; state }. shared/prewarm are the switch values to use: $true or $false
# when this decided or the caller passed it, $null when the caller's ARS_SHARED_KERNEL_CACHE decides. state is
# 'on' (build mode, and the build-mode default turned at least one switch on), 'off' (build mode, but
# -NoBuildModeKernelCache or the caller's choices left the default unused) or 'n/a' (not build mode, or -UseInstalledPackage). $Bound is $PSBoundParameters.
function Resolve-ArsBuildMode([string]$Scene, [string]$RepoRoot, $Bound, [bool]$Installed) {
    $sceneDir = Split-Path -Parent $Scene
    $build = ("$env:ARS_AGENT_TERMINAL".Trim() -eq '1') -and (-not $env:ARS_AGENT_TERMINAL_CWD) -and
        (Test-Path -LiteralPath (Join-Path $sceneDir '.git')) -and
        ([IO.Path]::GetFullPath($sceneDir).TrimEnd('\', '/') -ne [IO.Path]::GetFullPath($RepoRoot).TrimEnd('\', '/'))
    $shared = if ($Bound.ContainsKey('SharedKernelCache')) { [bool]$Bound['SharedKernelCache'] } else { $null }
    $prewarm = if ($Bound.ContainsKey('PrewarmAfterPrepare')) { [bool]$Bound['PrewarmAfterPrepare'] } else { $null }
    $optOut = $Bound.ContainsKey('NoBuildModeKernelCache') -and [bool]$Bound['NoBuildModeKernelCache']
    if ((-not $build) -or $Installed -or $optOut) {
        $state = if ($build -and -not $Installed) { 'off' } else { 'n/a' }
        return [ordered]@{ build_mode = [bool]$build; shared = $shared; prewarm = $prewarm; state = $state }
    }
    $defaulted = $false
    $envShared = "$([Environment]::GetEnvironmentVariable('ARS_SHARED_KERNEL_CACHE'))".Trim()
    if ($null -eq $shared -and -not $envShared) { $shared = $true; $defaulted = $true }
    if ($null -eq $prewarm) {
        # Prewarm needs the shared cache: on when the cache will be shared, off otherwise.
        $prewarm = if ($null -eq $shared) { $envShared -eq '1' } else { $shared }
        if ($prewarm) { $defaulted = $true }
    }
    return [ordered]@{ build_mode = $true; shared = $shared; prewarm = $prewarm; state = $(if ($defaulted) { 'on' } else { 'off' }) }
}

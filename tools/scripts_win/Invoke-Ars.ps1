<#
.SYNOPSIS
Run an ARS CLI command with the current checkout's code.

.DESCRIPTION
tools\launch\ars_runtime.py snapshots this checkout (src/ars and src/ars/front/editor/web, uncommitted changes
included) into a content-addressed snapshot under -RuntimeCacheRoot and builds an overlay
interpreter (role "cli") on top of -Python. The source is read once and the snapshot is exactly
what its digest describes; cache hits are reused without re-hashing, a runtime is verified only
when newly created, incomplete entries are rebuilt, and old snapshots are pruned automatically
(beyond the 5 most recent and unused for 7 days). -Python only selects the dependency environment; ARS code installed
in it is shadowed by the snapshot. -Python defaults to the main environment <ArtifactRoot>\envs\main (see SETUP.md), or the legacy envs\worker with a warning while the main one is not built; the "Env:" line and
launch-record.json (environment) record which one ran and whether it was chosen by default, explicitly or by fallback. If the snapshot cannot be prepared the command
fails; there is no fallback to an installed package.

All arguments after the wrapper options are passed to "python -m ars" unchanged, with two additions:
  * run, eval (not eval run), commands, worker, record, train, resets build, real2sim compare and real2sim iterate get
    "--candidate <checkout HEAD>" when no --candidate was given;
  * real2sim iterate gets "--worker-python <overlay python>" when no --worker-python was given.
The editor is not started here; use Start-Editor.ps1, which prepares separate server/worker roles.

Physics subcommands (run, eval, commands, worker, record, real2sim) require warp and newton in the
dependency environment and fail during preparation (exit 3) when they are missing; the other
subcommands require no extra module. The wrapper's own messages (runtime identity line, record
path) go to stderr; stdout carries only what ars itself prints, which is not pure JSON: Warp may
print its initialisation banner and module-load lines before the final JSON result. When the ars
result names an artifact_path (run, commands, record, eval, real2sim), a small launch-record.json
(schema ars.launch-record.v1) is written into that run directory; otherwise the identity is only
printed. Nothing is written under <ArtifactRoot>\launches. The exit
code is the ars exit code, or the ars_runtime exit code (1/2/3) when preparation fails. Native
stderr never aborts the wrapper, also when the caller redirects it with 2>&1; success is decided
only by exit codes.

Data and cache roots: commands without --output-root/--cache-root (and without ARS_DATA_ROOT /
ARS_CACHE_ROOT) write runs under <ArtifactRoot>\data and caches under <ArtifactRoot>\cache; the
wrapper passes the resolved root to the ars process as ARS_ARTIFACT_ROOT.

Kernel cache (opt-in, default off): -SharedKernelCache sets ARS_SHARED_KERNEL_CACHE=1 and
-KernelCacheRoot sets ARS_KERNEL_CACHE_ROOT for the ars process only, which then compiles Warp
kernels into one machine-wide cache (default <ArtifactRoot>\kernel-cache) instead of
<cache-root>\warp. The "Cache switches" line and launch-record.json (switches, kernel_cache) record
the mode. Prewarm explicitly with
".\tools\scripts_win\Invoke-Ars.ps1 -SharedKernelCache dev prewarm --repo <checkout>". Keep both off when profiling.

Wrapper options take one dash (-Python, -ArtifactRoot, -RuntimeCacheRoot, -DependencyPath); ars
options keep their double dash and pass through unchanged ("--steps 10" and "--steps=10" both work).
Wrapper option names are matched exactly, ignoring case. Double-dash options, including --out,
are passed to ars unchanged.

.EXAMPLE
.\tools\scripts_win\Invoke-Ars.ps1 run tests/fixtures/drop.json --steps 10 --device cpu --eager
#>
$WrapperOptions = @{
    Python = 'value'
    ArtifactRoot = 'value'
    RuntimeCacheRoot = 'value'
    DependencyPath = 'value'
    SharedKernelCache = 'switch'
    KernelCacheRoot = 'value'
}
$WrapperBoundParameters = @{}
foreach ($name in $WrapperOptions.Keys) { Set-Variable -Name $name -Value $null }
$ArsArguments = @()
$ErrorActionPreference = 'Stop'
# Resolve against the PowerShell location and drop trailing separators, because a quoted native
# argument ending in a backslash would escape its closing quote.
function Resolve-LaunchPath([string]$PathValue) {
    $fullPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($PathValue)
    if ($fullPath.Length -gt 3) { $fullPath = $fullPath.TrimEnd('\', '/') }
    return $fullPath
}
# Native stderr must not become a terminating error when a caller redirects it (2>&1) under
# Windows PowerShell 5.1; success is decided only by $LASTEXITCODE.
# Child variables (the resolved artifact root, kernel cache switches) apply to native children only,
# never to the calling session.
$ChildEnv = @{}
function Invoke-Native([scriptblock]$Command) {
    $ErrorActionPreference = 'Continue'
    $savedEnv = @{}
    foreach ($name in $ChildEnv.Keys) {
        $savedEnv[$name] = [Environment]::GetEnvironmentVariable($name)
        [Environment]::SetEnvironmentVariable($name, $ChildEnv[$name])
    }
    try { & $Command } finally { foreach ($name in $savedEnv.Keys) { [Environment]::SetEnvironmentVariable($name, $savedEnv[$name]) } }
}
function Test-ArsOption([string[]]$Values, [string]$Name) {
    foreach ($value in $Values) { if ($value -eq $Name -or $value.StartsWith($Name + '=')) { return $true } }
    return $false
}
try {
    for ($index = 0; $index -lt $args.Count; $index++) {
        $argument = $args[$index]
        if ($argument -match '^-(?!-)([^:]+)(?::(.*))?$' -and $WrapperOptions.ContainsKey($Matches[1])) {
            $name = $Matches[1]
            if ($WrapperOptions[$name] -eq 'switch') {
                $value = if ($Matches.ContainsKey(2)) { [bool]::Parse($Matches[2].TrimStart('$')) } else { $true }
            } elseif ($Matches.ContainsKey(2)) {
                $value = $Matches[2]
            } else {
                $index++
                if ($index -ge $args.Count) { throw "Missing value for -$name" }
                $value = $args[$index]
            }
            Set-Variable -Name $name -Value $value
            $WrapperBoundParameters[$name] = $value
        } else {
            $ArsArguments += $argument
        }
    }
    $positionals = @($ArsArguments | Where-Object { -not $_.StartsWith('-') })
    $command = if ($positionals.Count -gt 0) { $positionals[0] } else { '' }
    $operation = if ($positionals.Count -gt 1) { $positionals[1] } else { '' }
    if ($command -eq 'editor') {
        throw 'Invoke-Ars.ps1 does not start the editor. Use Start-Editor.ps1, which prepares matching server and worker runtimes from the current checkout.'
    }
    # Artifact root: -ArtifactRoot > ARS_ARTIFACT_ROOT (this process) > tools\launch\artifact-root.local.json >
    # tools\launch\artifact-root.json default > its legacy root (warning); see tools\launch\artifact_root.py.
    $RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    . (Join-Path $PSScriptRoot 'ArtifactRoot.ps1')
    $ArtifactRootInfo = Resolve-ArsArtifactRoot $ArtifactRoot $RepoRoot
    $ArtifactRoot = Resolve-LaunchPath $ArtifactRootInfo.path
    # The source snapshot holds no tools\, so the ars process gets the resolved root: its unspecified
    # --output-root/--cache-root and kernel-cache root (ars.base.records.artifacts.artifact_home) land under it.
    $ChildEnv['ARS_ARTIFACT_ROOT'] = $ArtifactRoot
    $ChildEnv['ARS_CATALOGUE_ROOT'] = $RepoRoot
    # Main dependency environment by default (see SETUP.md); legacy envs\worker only when it is not built yet,
    # from the artifact root when it has one, else from the legacy root.
    $MainEnv = Join-Path $ArtifactRoot 'envs\main'
    $MainReady = (Test-Path -LiteralPath (Join-Path $MainEnv 'ars-env.json') -PathType Leaf) -and (Test-Path -LiteralPath (Join-Path $MainEnv 'Scripts\python.exe') -PathType Leaf)
    $LegacyEnvRoot = if ((Test-Path -LiteralPath (Join-Path $ArtifactRoot 'envs\worker') -PathType Container) -or -not $ArtifactRootInfo.legacy) { $ArtifactRoot } else { $ArtifactRootInfo.legacy }
    $EnvChosenBy = if ($Python) { 'explicit' } elseif ($MainReady) { 'default' } else { 'fallback-legacy' }
    if (-not $Python) { $Python = if ($MainReady) { Join-Path $MainEnv 'Scripts\python.exe' } else { Join-Path $LegacyEnvRoot 'envs\worker\Scripts\python.exe' } }
    if ($EnvChosenBy -eq 'fallback-legacy') {
        [Console]::Error.WriteLine("Invoke-Ars: WARNING main environment not found ($MainEnv has no ars-env.json); using the legacy envs\worker in $LegacyEnvRoot. Build it once: python tools\env\provision_env.py build")
    }
    if (-not $RuntimeCacheRoot) { $RuntimeCacheRoot = Join-Path $ArtifactRoot 'source-runtime' }
    $Python = Resolve-LaunchPath $Python
    $RuntimeCacheRoot = Resolve-LaunchPath $RuntimeCacheRoot
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Dependency interpreter missing: $Python" }
    $runtimeTool = Join-Path $RepoRoot 'tools\launch\ars_runtime.py'
    if (-not (Test-Path -LiteralPath $runtimeTool -PathType Leaf)) { throw "Source runtime tool missing: $runtimeTool" }
    if ($SharedKernelCache) { $ChildEnv['ARS_SHARED_KERNEL_CACHE'] = '1' }
    if ($KernelCacheRoot) { $ChildEnv['ARS_KERNEL_CACHE_ROOT'] = Resolve-LaunchPath $KernelCacheRoot }
    if (-not $WrapperBoundParameters.ContainsKey('DependencyPath')) {
        $superDexPath = Join-Path $LegacyEnvRoot 'validation\f6-superdex-dependency'
        if (Test-Path -LiteralPath (Join-Path (Split-Path -Parent (Split-Path -Parent $Python)) 'ars-env.json') -PathType Leaf) {
            $DependencyPath = @()  # a provisioned environment carries SuperDex itself
        } elseif (Test-Path -LiteralPath $superDexPath -PathType Container) {
            $DependencyPath = @($superDexPath)
            [Console]::Error.WriteLine("Invoke-Ars: extra dependency path (SuperDex): $superDexPath")
        } else {
            $DependencyPath = @()
            [Console]::Error.WriteLine("Invoke-Ars: extra dependency path (SuperDex) not found, none added: $superDexPath")
        }
    }
    $prepareArguments = @('-I','-B',$runtimeTool,'prepare','--repo',$RepoRoot,'--cache-root',$RuntimeCacheRoot,'--role',"cli=$Python")
    if (@('run','eval','commands','worker','record','real2sim') -contains $command) { $prepareArguments += @('--require','cli=warp,newton') }
    foreach ($extraPath in @($DependencyPath | Where-Object { $_ })) {
        $prepareArguments += @('--extra-path',('cli=' + (Resolve-LaunchPath $extraPath)))
    }
    $prepareArguments += @('--launcher','Invoke-Ars')
    $prepareOutput = Invoke-Native { & $Python @prepareArguments }
    $prepareExit = $LASTEXITCODE
    if ($prepareExit -ne 0) {
        [Console]::Error.WriteLine("Invoke-Ars: current-checkout runtime preparation failed (ars_runtime exit $prepareExit; see the ars-runtime message above). No installed package is used as a fallback.")
        exit $prepareExit
    }
    $identityLine = @($prepareOutput | Where-Object { "$_".Trim() }) | Select-Object -Last 1
    $identity = "$identityLine" | ConvertFrom-Json
    if ($identity.schema -ne 'ars.launch-runtime.v1') { throw "Unexpected runtime identity: $identityLine" }
    $runtimePython = $identity.roles.cli.python
    if (-not $runtimePython -or -not (Test-Path -LiteralPath $runtimePython -PathType Leaf)) { throw "Prepared runtime interpreter missing: $runtimePython" }
    $head = $identity.git.head
    $needsCandidate = (@('run','commands','worker','record','train') -contains $command) -or
        ($command -eq 'eval' -and $operation -ne 'run') -or ($command -eq 'resets' -and $operation -eq 'build') -or
        ($command -eq 'real2sim' -and @('compare','iterate') -contains $operation)
    if ($needsCandidate -and -not (Test-ArsOption $ArsArguments '--candidate')) {
        if (-not $head) { throw "The checkout has no git HEAD; pass --candidate explicitly: $RepoRoot" }
        $ArsArguments += @('--candidate',$head)
    }
    if ($command -eq 'real2sim' -and $operation -eq 'iterate' -and -not (Test-ArsOption $ArsArguments '--worker-python')) {
        $ArsArguments += @('--worker-python',$runtimePython)
    }
    $shortDigests = foreach ($digest in @($identity.source.tree_sha256, $identity.source.package_digest, $identity.source.frontend_sha256)) {
        $text = "$digest"; if ($text.Length -gt 12) { $text.Substring(0,12) } else { $text }
    }
    $kernelMode = "$($identity.kernel_cache.mode)"
    [Console]::Error.WriteLine(("ARS current checkout: tree {0} package {1} frontend {2} HEAD {3} dirty paths {4}" -f
        $shortDigests[0], $shortDigests[1], $shortDigests[2], $head, @($identity.git.dirty_paths | Where-Object { $_ }).Count))
    $sharedState = if ($kernelMode -eq 'shared') { 'on' } else { 'off' }
    [Console]::Error.WriteLine("Cache switches: ARS_SHARED_KERNEL_CACHE=$sharedState")
    $cliEnv = $identity.roles.cli.environment
    $envLock = if (-not $cliEnv) { "$Python has no ars-env.json" } elseif (-not $cliEnv.lock_sha256) { 'no lock recorded' } else {
        "lock $("$($cliEnv.lock_sha256)".Substring(0,12)), " + $(if ($cliEnv.matches_repo_lock) { 'matches this checkout' } elseif ($null -eq $cliEnv.matches_repo_lock) { 'checkout has no lock' } else { 'DIFFERS from this checkout' }) }
    [Console]::Error.WriteLine(("Env: {0} ({1}; {2}) Artifact root: {3} ({4})" -f $(if ($cliEnv) { $cliEnv.name } else { 'unprovisioned' }), $envLock, $EnvChosenBy,
        $ArtifactRoot, $ArtifactRootInfo.source))
    if ($cliEnv -and $cliEnv.matches_repo_lock -eq $false) {
        [Console]::Error.WriteLine("Invoke-Ars: WARNING $($cliEnv.marker) was built from a different lock than this checkout's tools\env\main.lock.txt; rebuild: python tools\env\provision_env.py build")
    }
    # Kept in memory and written only into the run directory the ars result names.
    $launchRecord = [ordered]@{
        schema = 'ars.launch-record.v1'; mode = 'current-checkout'; launcher = 'Invoke-Ars'
        created_utc = [DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ssZ')
        git = [ordered]@{ head = $head; dirty_paths = @($identity.git.dirty_paths | Where-Object { $_ }) }
        source = [ordered]@{ tree_sha256 = $identity.source.tree_sha256; package_digest = $identity.source.package_digest
            frontend_sha256 = $identity.source.frontend_sha256; snapshot = $identity.source.snapshot }
        interpreters = [ordered]@{ cli = [ordered]@{ python = $runtimePython; dependency_python = $identity.roles.cli.dependency_python } }
        # dir is null in per-cache-root mode: the ars command's --cache-root (or ARS_CACHE_ROOT) decides it.
        switches = [ordered]@{ ARS_SHARED_KERNEL_CACHE = $sharedState
            AllowIkObjectives = $(if (Test-ArsOption $ArsArguments '--allow-ik-objectives') { 'on' } else { 'off' }) }
        kernel_cache = [ordered]@{ mode = $kernelMode; dir = $identity.roles.cli.kernel_cache_dir }
        environment = [ordered]@{ artifact_root = [ordered]@{ path = $ArtifactRoot; source = $ArtifactRootInfo.source }
            name = $(if ($cliEnv) { $cliEnv.name } else { $null }); chosen_by = $EnvChosenBy
            dependency_python = $Python; marker = $(if ($cliEnv) { $cliEnv.marker } else { $null })
            lock_sha256 = $(if ($cliEnv) { $cliEnv.lock_sha256 } else { $null }); repo_lock_sha256 = $identity.repo_lock_sha256
            matches_repo_lock = $(if ($cliEnv) { $cliEnv.matches_repo_lock } else { $null }) }
    }
} catch {
    [Console]::Error.WriteLine('Invoke-Ars: ' + $_.Exception.Message)
    exit 1
}
# Stream ars output unchanged and keep a copy to find the artifact_path of the final JSON result.
$arsOutput = New-Object System.Collections.Generic.List[string]
Invoke-Native { & $runtimePython -I -B -m ars @ArsArguments | ForEach-Object { $arsOutput.Add("$_"); $_ } }
$arsExit = $LASTEXITCODE
$artifactPath = $null
for ($index = $arsOutput.Count - 1; $index -ge 0 -and -not $artifactPath; $index--) {
    if ($arsOutput[$index] -ne '{') { continue }
    try {
        $result = (($arsOutput.GetRange($index, $arsOutput.Count - $index)) -join "`n") | ConvertFrom-Json
        if ($result.artifact_path) { $artifactPath = "$($result.artifact_path)" }
    } catch { continue }
}
if ($artifactPath -and (Test-Path -LiteralPath $artifactPath -PathType Container)) {
    $linkedRecord = Join-Path $artifactPath 'launch-record.json'
    try {
        [IO.File]::WriteAllText($linkedRecord, ($launchRecord | ConvertTo-Json -Depth 6), (New-Object Text.UTF8Encoding $false))
        [Console]::Error.WriteLine("Invoke-Ars: launch record written to $linkedRecord")
    } catch {
        [Console]::Error.WriteLine("Invoke-Ars: could not write launch-record.json into $artifactPath ($($_.Exception.Message)); the identity was only printed")
    }
} else {
    [Console]::Error.WriteLine('Invoke-Ars: no artifact_path in the ars result; the launch identity was only printed')
}
exit $arsExit

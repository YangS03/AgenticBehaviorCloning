<#
.SYNOPSIS
Start the ARS editor (server + owned worker) from the current checkout.

.DESCRIPTION
Default (latest): tools\launch\ars_runtime.py snapshots this checkout (src/ars and src/ars/front/editor/web,
uncommitted changes included) into a content-addressed snapshot under -RuntimeCacheRoot and builds
per-role overlay interpreters. The source is read once and the snapshot is exactly what its digest
describes; cache hits are reused without re-hashing, a runtime is verified only when newly created,
incomplete entries are rebuilt, and old snapshots are pruned automatically (beyond the 5 most
recent and unused for 7 days). -ServerPython and -WorkerPython only select the dependency environments
(aiohttp for the server, warp/newton for the worker); the ARS code they may have installed is
shadowed by the snapshot. Both default to the main environment <ArtifactRoot>\envs\main (see SETUP.md); without it the legacy envs\ui-server and envs\worker are
used with a warning. The "Env:" line and launch-record.json (environment: artifact_root path and source,
name, lock, chosen_by default/explicit/fallback-legacy, Nyx status and missing modules) record which one ran.
-ArtifactRoot defaults to ARS_ARTIFACT_ROOT (this process), then tools\launch\artifact-root.local.json
(untracked, this machine), then the repository default in tools\launch\artifact-root.json. The server and the worker run the same snapshot and the candidate is the
checkout HEAD. If the snapshot cannot be prepared the launch fails; there is no fallback to an
installed package.

-UseInstalledPackage (historical reproduction only): run the ARS package installed in the given
interpreters, exactly as earlier launches did. That code is NOT the current checkout, and the
--candidate passed is still the current checkout HEAD, not the origin of the installed package.

In both modes one identity line is printed and a small launch-record.json (schema
ars.launch-record.v1, mode current-checkout or installed) is written into the editor run directory
as soon as the server names it: on the first ars.editor-http-ready.v1 line, or ars.editor-ready.v1
for older installed candidates that print only that line. Nothing is written under
<ArtifactRoot>\launches. Server output stays visible in the console and the script exits with the
server's exit code.

-AllowIkObjectives lets the owned worker execute the Python IK objectives a scene declares under
robots[].ik.objective (arbitrary code with your privileges, loaded only from inside the scene's
directory and pinned by SHA256). Without it such a scene fails to load with a clear reason (shown in the
editor's startup error). launch-record.json switches.AllowIkObjectives records on/off.

Kernel cache (opt-in, default off): Warp kernels compile into <CacheRoot>\warp. -SharedKernelCache
sets ARS_SHARED_KERNEL_CACHE=1 for the launched processes, which then use one machine-wide cache
(-KernelCacheRoot or ARS_KERNEL_CACHE_ROOT, default <ArtifactRoot>\kernel-cache).
-PrewarmAfterPrepare (needs the shared cache) starts "ars dev prewarm" in the background for the
default fixtures plus -Scene on -Device; it skips work already done for the installed dependencies.
The "Cache switches" line and launch-record.json (switches, plus kernel_cache with the directory
and the prewarm process: pid of the working interpreter, launcher_pid of the venv launcher, logs)
record the mode. Keep both off when profiling or measuring cold starts.
In build mode (Agent CLI panel on with ARS_AGENT_TERMINAL=1, no ARS_AGENT_TERMINAL_CWD, and -Scene at the root of a
Git repository other than this checkout) both default to on; -NoBuildModeKernelCache keeps them off, and an explicit
-SharedKernelCache[:$false], -PrewarmAfterPrepare[:$false] or ARS_SHARED_KERNEL_CACHE=0/1 wins (tools\scripts_win\BuildMode.ps1). switches.BuildModeKernelCache records on
(the build-mode default turned one on), off (build mode, the caller chose) or n/a; other launches are unchanged.
Neighbour prewarm (ARS_PREWARM_NEIGHBOURS=1 for the server): after the scene is READY and after every reload the editor
prewarms the scene with 1 and 2 dummy free boxes added (plus one variant above 32 DOF), so the solver kernels keyed by
the DOF count are compiled before the next edit adds an object. On by default in build mode when the background
prewarm is on; -NoPrewarmNeighbours turns it off, and ARS_PREWARM_NEIGHBOURS=0/1 in the caller's environment wins.
switches.PrewarmNeighbours records on/off.
#>
param(
    [string]$Scene = 'tests/fixtures/drop.json',
    [string]$Device = 'cuda:0',
    [int]$Port = 8090,
    [string]$ArtifactRoot,
    [string]$CacheRoot,
    [string]$ServerPython,
    [string]$WorkerPython,
    [string]$RuntimeCacheRoot,
    [string[]]$WorkerDependencyPath,
    [switch]$Eager,
    [switch]$Checkpoints,
    [switch]$AllowIkObjectives,
    [switch]$UseInstalledPackage,
    [switch]$SharedKernelCache,
    [string]$KernelCacheRoot,
    [switch]$PrewarmAfterPrepare,
    [switch]$NoBuildModeKernelCache,
    [switch]$NoPrewarmNeighbours
)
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
function Write-JsonFile([string]$PathValue, $Value) {
    [IO.File]::WriteAllText($PathValue, ($Value | ConvertTo-Json -Depth 6), (New-Object Text.UTF8Encoding $false))
}
# Artifact root (environments, runs, snapshots, caches): -ArtifactRoot > ARS_ARTIFACT_ROOT (this process) >
# tools\launch\artifact-root.local.json > tools\launch\artifact-root.json default > its legacy root (warning).
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
. (Join-Path $PSScriptRoot 'ArtifactRoot.ps1')
$ArtifactRootInfo = Resolve-ArsArtifactRoot $ArtifactRoot $RepoRoot
$ArtifactRoot = Resolve-LaunchPath $ArtifactRootInfo.path
Write-Host "Artifact root: $ArtifactRoot ($($ArtifactRootInfo.source))"
# The source snapshot holds no tools\, so children get the resolved root: their unspecified data, cache and
# kernel-cache roots (ars.base.records.artifacts.artifact_home) land under it.
$ChildEnv['ARS_ARTIFACT_ROOT'] = $ArtifactRoot
$ChildEnv['ARS_CATALOGUE_ROOT'] = $RepoRoot
if (-not $CacheRoot) { $CacheRoot = Join-Path $ArtifactRoot 'ui03-cache' }
# One main dependency environment (see SETUP.md): both roles default to <ArtifactRoot>\envs\main once
# tools\env\provision_env.py has built it (ars-env.json marks it complete). Without it the launch falls back
# to the legacy envs\ui-server + envs\worker (no Nyx) with a warning; explicit paths are recorded as such.
# The legacy envs live in the artifact root when it has them, else in the legacy root (read-only).
$MainEnv = Join-Path $ArtifactRoot 'envs\main'
$MainPython = Join-Path $MainEnv 'Scripts\python.exe'
$MainReady = (Test-Path -LiteralPath (Join-Path $MainEnv 'ars-env.json') -PathType Leaf) -and (Test-Path -LiteralPath $MainPython -PathType Leaf)
$LegacyEnvRoot = if ((Test-Path -LiteralPath (Join-Path $ArtifactRoot 'envs\worker') -PathType Container) -or -not $ArtifactRootInfo.legacy) { $ArtifactRoot } else { $ArtifactRootInfo.legacy }
$ExplicitRoles = @(@(@('ServerPython','server'),@('WorkerPython','worker')) | Where-Object { $PSBoundParameters.ContainsKey($_[0]) } | ForEach-Object { $_[1] })
$EnvChosenBy = if ($ExplicitRoles.Count) { 'explicit' } elseif ($MainReady) { 'default' } else { 'fallback-legacy' }
if (-not $ServerPython) { $ServerPython = if ($MainReady) { $MainPython } else { Join-Path $LegacyEnvRoot 'envs\ui-server\Scripts\python.exe' } }
if (-not $WorkerPython) { $WorkerPython = if ($MainReady) { $MainPython } else { Join-Path $LegacyEnvRoot 'envs\worker\Scripts\python.exe' } }
if (-not $MainReady -and $ExplicitRoles.Count -lt 2) {
    Write-Warning ("Main environment not found ($MainEnv has no ars-env.json); using the legacy envs\ui-server / envs\worker in $LegacyEnvRoot, which have no Nyx renderer. " +
        "Build it once: python tools\env\provision_env.py build (see SETUP.md)")
}
if (-not $RuntimeCacheRoot) { $RuntimeCacheRoot = Join-Path $ArtifactRoot 'source-runtime' }
$CacheRoot = Resolve-LaunchPath $CacheRoot
$ServerPython = Resolve-LaunchPath $ServerPython
$WorkerPython = Resolve-LaunchPath $WorkerPython
$RuntimeCacheRoot = Resolve-LaunchPath $RuntimeCacheRoot
if (-not [IO.Path]::IsPathRooted($Scene)) { $Scene = Join-Path $RepoRoot $Scene }
$Scene = Resolve-LaunchPath $Scene
foreach ($requiredPath in @($Scene, $ServerPython, $WorkerPython)) {
    if (-not (Test-Path -LiteralPath $requiredPath -PathType Leaf)) { throw "Required file missing: $requiredPath" }
}
$gitRoot = $RepoRoot.Replace("\", "/")
# Build mode (a scene-repository scene with the Agent CLI panel on): the shared kernel cache and the background
# prewarm default to on, unless the caller chose them (tools\scripts_win\BuildMode.ps1, see SETUP.md).
. (Join-Path $PSScriptRoot 'BuildMode.ps1')
$BuildModeInfo = Resolve-ArsBuildMode $Scene $RepoRoot $PSBoundParameters ([bool]$UseInstalledPackage)
if ($BuildModeInfo.state -ne 'n/a') {
    if ($null -ne $BuildModeInfo.shared) { $SharedKernelCache = [switch][bool]$BuildModeInfo.shared }
    if ($null -ne $BuildModeInfo.prewarm) { $PrewarmAfterPrepare = [switch][bool]$BuildModeInfo.prewarm }
}
if ($SharedKernelCache) { $ChildEnv['ARS_SHARED_KERNEL_CACHE'] = '1' }
if ($KernelCacheRoot) { $ChildEnv['ARS_KERNEL_CACHE_ROOT'] = Resolve-LaunchPath $KernelCacheRoot }
$prewarmRecord = $null
if ($UseInstalledPackage) {
    if ($SharedKernelCache -or $KernelCacheRoot -or $PrewarmAfterPrepare) { throw 'The kernel cache switches need the current checkout; they are not supported with -UseInstalledPackage.' }
    # Installed packages always compile into <CacheRoot>\warp.
    $ChildEnv['ARS_SHARED_KERNEL_CACHE'] = $null; $ChildEnv['ARS_KERNEL_CACHE_ROOT'] = $null
    $kernelMode = 'per-cache-root'
    # Historical mode: the installed package in each interpreter is the code that runs.
    $digestProbe = 'from ars.app.runtime.session.process import package_digest; print(package_digest())'
    $serverDigest = Invoke-Native { & $ServerPython -I -B -c $digestProbe }
    if ($LASTEXITCODE -ne 0) { throw "Cannot inspect the ars package installed in $ServerPython" }
    $workerDigest = Invoke-Native { & $WorkerPython -I -B -c $digestProbe }
    if ($LASTEXITCODE -ne 0) { throw "Cannot inspect the ars package installed in $WorkerPython" }
    # Validate both installed roles before opening any listener or spawning physics.
    if ($Checkpoints) {
        foreach ($role in @(@($ServerPython,'editor'),@($WorkerPython,'worker'))) {
            $cliHelp = Invoke-Native { & $role[0] -I -B -m ars $role[1] --help 2>&1 }
            if ($LASTEXITCODE -ne 0 -or ($cliHelp -join "`n") -notmatch '--checkpoints') {
                throw "Installed $($role[1]) does not support checkpoints: $($role[0]). Install the same checkpoint candidate wheel in both roles."
            }
        }
        if ("$serverDigest" -ne "$workerDigest") { throw 'Server and worker installed sources differ; install the same candidate wheel.' }
    }
    $candidate = Invoke-Native { & git -c "safe.directory=$gitRoot" -C $RepoRoot rev-parse HEAD }
    if ($LASTEXITCODE -ne 0 -or -not $candidate) { throw 'Cannot resolve candidate HEAD' }
    $candidate = "$candidate".Trim()
    $candidateNote = 'the --candidate passed is the current checkout HEAD, not the origin of the installed package'
    Write-Warning ("-UseInstalledPackage: running the ars package INSTALLED in $ServerPython (package digest $("$serverDigest".Trim())). " +
        "This is NOT the current checkout $RepoRoot; $candidateNote. Use this mode for historical reproduction only.")
    $serverRuntime = $ServerPython
    $workerRuntime = $WorkerPython
    $launchRecord = [ordered]@{
        schema = 'ars.launch-record.v1'; mode = 'installed'; launcher = 'Start-Editor'
        created_utc = [DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ssZ')
        git = [ordered]@{ head = $candidate; dirty_paths = $null }
        interpreters = [ordered]@{
            server = [ordered]@{ python = $ServerPython; dependency_python = $ServerPython; installed_package_digest = "$serverDigest".Trim() }
            worker = [ordered]@{ python = $WorkerPython; dependency_python = $WorkerPython; installed_package_digest = "$workerDigest".Trim() }
        }
        note = $candidateNote + '; git.dirty_paths is not recorded because the checkout is not the code that runs'
        kernel_cache = [ordered]@{ mode = $kernelMode; dir = (Join-Path $CacheRoot 'warp'); prewarm = $null }
    }
} else {
    # Default mode: snapshot the current checkout and run it on top of the dependency interpreters.
    $runtimeTool = Join-Path $RepoRoot 'tools\launch\ars_runtime.py'
    if (-not (Test-Path -LiteralPath $runtimeTool -PathType Leaf)) { throw "Source runtime tool missing: $runtimeTool" }
    if (-not $PSBoundParameters.ContainsKey('WorkerDependencyPath')) {
        $superDexPath = Join-Path $LegacyEnvRoot 'validation\f6-superdex-dependency'
        if (Test-Path -LiteralPath (Join-Path (Split-Path -Parent (Split-Path -Parent $WorkerPython)) 'ars-env.json') -PathType Leaf) {
            # A provisioned environment carries SuperDex itself (tools\env\requirements-nodeps.in).
            $WorkerDependencyPath = @()
        } elseif (Test-Path -LiteralPath $superDexPath -PathType Container) {
            $WorkerDependencyPath = @($superDexPath)
            Write-Host "Worker extra dependency path (SuperDex): $superDexPath"
        } else {
            $WorkerDependencyPath = @()
            Write-Host "Worker extra dependency path (SuperDex) not found, none added: $superDexPath"
        }
    }
    $prepareArguments = @('-I','-B',$runtimeTool,'prepare','--repo',$RepoRoot,'--cache-root',$RuntimeCacheRoot,
        '--role',"server=$ServerPython",'--role',"worker=$WorkerPython",
        '--require','server=aiohttp','--require','worker=warp,newton','--optional','worker=gs_nyx,torch')
    foreach ($dependencyPath in @($WorkerDependencyPath | Where-Object { $_ })) {
        $prepareArguments += @('--extra-path',('worker=' + (Resolve-LaunchPath $dependencyPath)))
    }
    $prepareArguments += @('--launcher','Start-Editor')
    $prepareOutput = Invoke-Native { & $ServerPython @prepareArguments }
    $prepareExit = $LASTEXITCODE
    if ($prepareExit -ne 0) {
        throw "Current-checkout runtime preparation failed (ars_runtime exit $prepareExit; see the ars-runtime message above). No server was started and no installed package is used as a fallback."
    }
    $identityLine = @($prepareOutput | Where-Object { "$_".Trim() }) | Select-Object -Last 1
    $identity = "$identityLine" | ConvertFrom-Json
    if ($identity.schema -ne 'ars.launch-runtime.v1') { throw "Unexpected runtime identity: $identityLine" }
    $candidate = $identity.git.head
    if (-not $candidate) { throw "The checkout has no git HEAD; a 40-hex candidate commit is required: $RepoRoot" }
    $serverRuntime = $identity.roles.server.python
    $workerRuntime = $identity.roles.worker.python
    foreach ($runtimePython in @($serverRuntime, $workerRuntime)) {
        if (-not $runtimePython -or -not (Test-Path -LiteralPath $runtimePython -PathType Leaf)) { throw "Prepared runtime interpreter missing: $runtimePython" }
    }
    $kernelMode = "$($identity.kernel_cache.mode)"
    $kernelDir = if ($kernelMode -eq 'shared') { $identity.roles.worker.kernel_cache_dir } else { Join-Path $CacheRoot 'warp' }
    if ($PrewarmAfterPrepare) {
        if ($kernelMode -ne 'shared' -or -not $kernelDir) { throw '-PrewarmAfterPrepare needs the shared kernel cache (-SharedKernelCache) and warp/newton in the worker environment.' }
        $prewarmLogs = Join-Path $identity.kernel_cache.root 'logs'
        New-Item -ItemType Directory -Force -Path $prewarmLogs | Out-Null
        $prewarmLog = Join-Path $prewarmLogs ('prewarm-' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ') + '-' + $PID)
        $prewarmArguments = (@('-I','-B','-m','ars','dev','prewarm','--background','--repo',$RepoRoot,'--scene',$Scene,'--device',$Device) |
            ForEach-Object { '"' + $_ + '"' }) -join ' '
        $prewarmProcess = Invoke-Native { Start-Process -FilePath $workerRuntime -ArgumentList $prewarmArguments -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput ($prewarmLog + '.out.log') -RedirectStandardError ($prewarmLog + '.log') }
        # The worker runtime is a venv launcher (pyvenv.cfg beside Scripts) that runs the real interpreter as
        # its child with the same arguments. Record that interpreter as pid (it compiles, lowers its own
        # priority and starts the per-target processes, which run "-m ars.app.runtime.prewarm" and do not match)
        # and the launcher as launcher_pid. A runtime that is not a venv is the interpreter itself.
        $launcherPid = $prewarmProcess.Id
        $prewarmPid = $null
        if (Test-Path -LiteralPath (Join-Path (Split-Path -Parent (Split-Path -Parent $workerRuntime)) 'pyvenv.cfg') -PathType Leaf) {
            $deadline = [DateTime]::UtcNow.AddSeconds(10)
            while (-not $prewarmPid -and [DateTime]::UtcNow -lt $deadline) {
                $child = @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$launcherPid" -ErrorAction SilentlyContinue |
                    Where-Object { "$($_.CommandLine)" -match '"?-m"?\s+"?ars"?\s+"?dev"?\s+"?prewarm\b' }) | Select-Object -First 1
                if ($child) { $prewarmPid = [int]$child.ProcessId } elseif ($prewarmProcess.HasExited) { break } else { Start-Sleep -Milliseconds 100 }
            }
            if (-not $prewarmPid) { Write-Warning "Could not find the prewarm interpreter under launcher pid $launcherPid; recording the launcher pid" }
        }
        $prewarmRecord = [ordered]@{ pid = $(if ($prewarmPid) { $prewarmPid } else { $launcherPid }); launcher_pid = $(if ($prewarmPid) { $launcherPid } else { $null })
            log = ($prewarmLog + '.log'); result = ($prewarmLog + '.out.log') }
        Write-Host "Background kernel prewarm started (pid $($prewarmRecord.pid), launcher pid $launcherPid); progress in $($prewarmLog).log"
    }
    $dirtyCount = @($identity.git.dirty_paths | Where-Object { $_ }).Count
    $shortDigests = foreach ($digest in @($identity.source.tree_sha256, $identity.source.package_digest, $identity.source.frontend_sha256)) {
        $text = "$digest"; if ($text.Length -gt 12) { $text.Substring(0,12) } else { $text }
    }
    Write-Host ("ARS current checkout: tree {0} package {1} frontend {2} HEAD {3} dirty paths {4}" -f
        $shortDigests[0], $shortDigests[1], $shortDigests[2], $candidate, $dirtyCount)
    $launchRecord = [ordered]@{
        schema = 'ars.launch-record.v1'; mode = 'current-checkout'; launcher = 'Start-Editor'
        created_utc = [DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ssZ')
        git = [ordered]@{ head = $candidate; dirty_paths = @($identity.git.dirty_paths | Where-Object { $_ }) }
        source = [ordered]@{ tree_sha256 = $identity.source.tree_sha256; package_digest = $identity.source.package_digest
            frontend_sha256 = $identity.source.frontend_sha256; snapshot = $identity.source.snapshot }
        interpreters = [ordered]@{
            server = [ordered]@{ python = $serverRuntime; dependency_python = $identity.roles.server.dependency_python }
            worker = [ordered]@{ python = $workerRuntime; dependency_python = $identity.roles.worker.dependency_python }
        }
        kernel_cache = [ordered]@{ mode = $kernelMode; dir = $kernelDir; prewarm = $prewarmRecord }
    }
}
# Neighbour prewarm (see SETUP.md): build-mode default together with the background prewarm; the server
# starts "ars dev prewarm --neighbours" after each READY revision. -NoPrewarmNeighbours or the caller's ARS_PREWARM_NEIGHBOURS wins.
$neighboursCaller = "$([Environment]::GetEnvironmentVariable('ARS_PREWARM_NEIGHBOURS'))".Trim()
if ($NoPrewarmNeighbours) { $ChildEnv['ARS_PREWARM_NEIGHBOURS'] = '0' }
elseif (-not $neighboursCaller -and $BuildModeInfo.build_mode -and $prewarmRecord) { $ChildEnv['ARS_PREWARM_NEIGHBOURS'] = '1' }
$neighboursValue = if ($ChildEnv.ContainsKey('ARS_PREWARM_NEIGHBOURS')) { $ChildEnv['ARS_PREWARM_NEIGHBOURS'] } else { $neighboursCaller }
# Dependency environment as this launch used it (see SETUP.md): ars_runtime reports each role's ars-env.json
# and which optional Nyx modules the worker lacks (find_spec only). Recorded so a missing renderer is attributable.
$workerEnv = $null; $serverEnv = $null; $nyxMissing = @(); $repoLock = $null
if (-not $UseInstalledPackage) {
    $workerEnv = $identity.roles.worker.environment; $serverEnv = $identity.roles.server.environment
    $nyxMissing = @($identity.roles.worker.optional_missing | Where-Object { $_ }); $repoLock = $identity.repo_lock_sha256
}
$nyxStatus = if ($UseInstalledPackage) { 'not-probed' } elseif ($nyxMissing.Count) { 'unavailable' } elseif ($Device -notlike 'cuda*') { 'needs-cuda' } else { 'available' }
$launchRecord.environment = [ordered]@{
    artifact_root = [ordered]@{ path = $ArtifactRoot; source = $ArtifactRootInfo.source }
    name = $(if ($workerEnv) { $workerEnv.name } else { $null }); chosen_by = $EnvChosenBy; explicit_roles = $ExplicitRoles
    dependency_python = $WorkerPython; server_dependency_python = $ServerPython
    server_environment = $(if ($serverEnv) { $serverEnv.name } else { $null })
    marker = $(if ($workerEnv) { $workerEnv.marker } else { $null }); lock_sha256 = $(if ($workerEnv) { $workerEnv.lock_sha256 } else { $null })
    repo_lock_sha256 = $repoLock; matches_repo_lock = $(if ($workerEnv) { $workerEnv.matches_repo_lock } else { $null })
    nyx = [ordered]@{ status = $nyxStatus; missing = $nyxMissing }
}
$envLock = if (-not $workerEnv) { "$WorkerPython has no ars-env.json" } elseif (-not $workerEnv.lock_sha256) { 'no lock recorded' } else {
    "lock $("$($workerEnv.lock_sha256)".Substring(0,12)), " + $(if ($workerEnv.matches_repo_lock) { 'matches this checkout' } elseif ($null -eq $workerEnv.matches_repo_lock) { 'checkout has no lock' } else { 'DIFFERS from this checkout' }) }
$nyxText = switch ($nyxStatus) { 'unavailable' { "unavailable (missing $($nyxMissing -join ', '))" } 'needs-cuda' { 'needs -Device cuda' } default { $nyxStatus } }
Write-Host ("Env: {0} ({1}; {2}) Nyx: {3}" -f $(if ($workerEnv) { $workerEnv.name } else { 'unprovisioned' }), $envLock, $EnvChosenBy, $nyxText)
if ($workerEnv -and $workerEnv.matches_repo_lock -eq $false) {
    Write-Warning "$($workerEnv.marker) was built from a different lock than this checkout's tools\env\main.lock.txt; rebuild: python tools\env\provision_env.py build"
}
# Render cache and warm-up switches as this run sees them (see SETUP.md); recorded so timings can be attributed.
function Get-SwitchState([string]$Name) {
    $value = [Environment]::GetEnvironmentVariable($Name)
    if ($null -ne $value -and @('0', 'false', 'off', 'no') -contains $value.Trim().ToLowerInvariant()) { 'off' } else { 'on' }
}
$launchRecord.switches = [ordered]@{ ARS_RENDER_WARMUP = (Get-SwitchState 'ARS_RENDER_WARMUP'); ARS_RENDER_MESH_CACHE = (Get-SwitchState 'ARS_RENDER_MESH_CACHE')
    # Default off; the effective mode comes from ars_runtime.py (see kernel_cache for the directory and prewarm).
    ARS_SHARED_KERNEL_CACHE = $(if ($kernelMode -eq 'shared') { 'on' } else { 'off' }); PrewarmAfterPrepare = $(if ($prewarmRecord) { 'on' } else { 'off' })
    # on: build mode turned the shared cache and/or prewarm on by default; off: build mode, the caller chose; n/a: not build mode.
    BuildModeKernelCache = $BuildModeInfo.state
    # on: the editor prewarms +1/+2 free-box neighbours of each READY revision (ARS_PREWARM_NEIGHBOURS=1).
    PrewarmNeighbours = $(if ("$neighboursValue" -eq '1') { 'on' } else { 'off' }) }
Write-Host ("Cache switches: ARS_RENDER_WARMUP={0} ARS_RENDER_MESH_CACHE={1} ARS_SHARED_KERNEL_CACHE={2} PrewarmAfterPrepare={3} BuildModeKernelCache={4} PrewarmNeighbours={5}" -f $launchRecord.switches.ARS_RENDER_WARMUP,
    $launchRecord.switches.ARS_RENDER_MESH_CACHE, $launchRecord.switches.ARS_SHARED_KERNEL_CACHE, $launchRecord.switches.PrewarmAfterPrepare,
    $launchRecord.switches.BuildModeKernelCache, $launchRecord.switches.PrewarmNeighbours)
# Agent CLI panel (see SETUP.md): default off, only 1 is on; the server refuses any other value at startup.
$launchRecord.switches.ARS_AGENT_TERMINAL = $(if ("$env:ARS_AGENT_TERMINAL".Trim() -eq '1') { 'on' } else { 'off' })
if ($launchRecord.switches.ARS_AGENT_TERMINAL -eq 'on') {
    Write-Host 'Agent switches: ARS_AGENT_TERMINAL=on (agent CLI sessions can run commands and edit files after approval)'
    # ARS tools for the agent (MCP endpoint /agent/mcp): on with the panel unless ARS_AGENT_MCP=0; the server refuses other values.
    $launchRecord.switches.ARS_AGENT_MCP = $(if ("$env:ARS_AGENT_MCP".Trim() -eq '0') { 'off' } else { 'on' })
    Write-Host ("Agent switches: ARS_AGENT_MCP={0} (scene reads, and ARS writes after approval in the panel)" -f $launchRecord.switches.ARS_AGENT_MCP)
    # The Codex Windows sandbox cannot grant itself write access to a directory owned by Administrators: detect and record, never fix.
    $launchRecord.switches.ARS_AGENT_ARS_CLI = $(if ("$env:ARS_AGENT_ARS_CLI".Trim() -eq '0') { 'off' } else { 'on' })
    # Build mode (agent_terminal routes._agent_cwd): a scene file at the root of a Git repository other than this checkout
    # runs the agent in that repository's .agent\ folder, which the editor creates as the current user when it is missing.
    $sceneDir = Split-Path -Parent $Scene
    $buildMode = $BuildModeInfo.build_mode  # Resolve-ArsBuildMode (tools\scripts_win\BuildMode.ps1)
    $agentCwd = $(if ($env:ARS_AGENT_TERMINAL_CWD) { $env:ARS_AGENT_TERMINAL_CWD } elseif ($buildMode) { Join-Path $sceneDir '.agent' } else { (Get-Location).Path })
    $launchRecord.agent_cwd = $agentCwd
    if ($buildMode -and -not (Test-Path -LiteralPath $agentCwd)) {
        $launchRecord.agent_cwd_owner = 'created by the editor (current user)'
    } else {
        try {
            $agentOwner = (Get-Acl -LiteralPath $agentCwd -ErrorAction Stop).Owner
            $launchRecord.agent_cwd_owner = $agentOwner
            if ($agentOwner -match 'Administrators$' -and $agentOwner -ne [Security.Principal.WindowsIdentity]::GetCurrent().Name) {
                $launchRecord.agent_cwd_warning = 'agent cwd is owned by Administrators; sandboxed workspace-write commands will fail (os error 5)'
                Write-Warning ("Agent cwd {0} is owned by {1}: the Codex sandbox cannot grant itself write access there. Use a directory created by the current user." -f $agentCwd, $agentOwner)
            }
        } catch { $launchRecord.agent_cwd_owner = 'unknown: ' + $_.Exception.Message }
    }
}
# Checkpoint assets and execution mode are checked with the worker code that will actually run.
if ($Checkpoints) {
    $assetProbe = @'
import sys
from pathlib import Path
from ars.base.project.loading import load_project
from ars.base.contracts.robots.pack import read_manifest
config,_=load_project(Path(sys.argv[1]))
for robot in config.model_robots:
    for pack,sha in [(robot.pack,robot.pack_sha256)]+[(a.pack,a.pack_sha256) for a in robot.attachments]:
        manifest,_=read_manifest(pack,sha)
        if not (Path(robot.source_root)/manifest['entry']).is_file():
            raise ValueError('Missing source asset: '+manifest['entry']+'; configure the explicit source_root')
from ars.base.contracts.checkpoint import assess_configuration
result=assess_configuration(config,device=sys.argv[2],use_cuda_graph=sys.argv[3]=='graph',num_worlds=None)
if result['issues']:raise ValueError(str(result['issues']))
'@
    $executionMode = if ($Eager) { 'eager' } else { 'graph' }
    Invoke-Native { & $workerRuntime -I -B -c $assetProbe $Scene $Device $executionMode }
    if ($LASTEXITCODE -ne 0) { throw 'Checkpoint asset/mode preflight failed; no server was started.' }
}
$editorArguments = @('-I','-B','-m','ars','editor',$Scene,'--worker-python',$workerRuntime,'--device',$Device,'--candidate',$candidate,'--port',$Port,'--output-root',$ArtifactRoot,'--cache-root',$CacheRoot)
if ($Eager) { $editorArguments += '--eager' }
if ($Checkpoints) { $editorArguments += '--checkpoints' }
if ($AllowIkObjectives) { $editorArguments += '--allow-ik-objectives' }
$launchRecord.switches.AllowIkObjectives = $(if ($AllowIkObjectives) { 'on' } else { 'off' })
# Stream server output line by line; on the first line naming the run directory write the record there.
$launchState = @{ Linked = $false }
Invoke-Native {
    & $serverRuntime @editorArguments | ForEach-Object {
        $_
        if (-not $launchState.Linked -and ("$_" -like '*"ars.editor-http-ready.v1"*' -or "$_" -like '*"ars.editor-ready.v1"*')) {
            $launchState.Linked = $true
            try {
                $ready = "$_" | ConvertFrom-Json
                $linkedRecord = Join-Path $ready.artifact_path 'launch-record.json'
                Write-JsonFile $linkedRecord $launchRecord
                Write-Host "Launch record written to $linkedRecord"
            } catch {
                Write-Warning "Could not write launch-record.json into the editor run ($($_.Exception.Message)); the launch identity was only printed"
            }
        }
    }
}
$serverExit = $LASTEXITCODE
if (-not $launchState.Linked) { Write-Warning "The server did not report ars.editor-http-ready.v1 or ars.editor-ready.v1; the launch identity was only printed" }
exit $serverExit

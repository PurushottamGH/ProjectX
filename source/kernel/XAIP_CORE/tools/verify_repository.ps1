# Run from any directory. All development scratch stays inside ProjectX.
$ErrorActionPreference = 'Stop'
$coreRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$projectRoot = [IO.Path]::GetFullPath((Join-Path $coreRoot '..'))
$scratchRoot = Join-Path $projectRoot '.phase34-tmp'
# Resolve once: the runtime installation deliberately does not contain pytest.
$developmentPython = (& python -B -c "import sys; print(sys.executable)").Trim()
if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $developmentPython -PathType Leaf)) { throw 'Development Python is unavailable' }
function Remove-EmptyPhaseScratch {
    foreach ($phaseScratch in @(Get-ChildItem -LiteralPath $projectRoot -Directory -Force -Filter '.phase*-tmp')) {
        $phasePath = [IO.Path]::GetFullPath($phaseScratch.FullName)
        if ([IO.Path]::GetDirectoryName($phasePath) -ne $projectRoot) { throw 'Phase scratch escaped ProjectX' }
        # A non-empty owner tree is never touched, including its empty children.
        $pending = [Collections.Generic.Stack[string]]::new()
        $directories = [Collections.Generic.List[string]]::new()
        $pending.Push($phasePath)
        $emptyTree = $true
        while ($pending.Count -gt 0 -and $emptyTree) {
            $directory = $pending.Pop()
            $item = Get-Item -LiteralPath $directory -Force
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { $emptyTree = $false; break }
            $directories.Add($directory)
            foreach ($entry in @(Get-ChildItem -LiteralPath $directory -Force)) {
                if (-not $entry.PSIsContainer -or ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint)) { $emptyTree = $false; break }
                $pending.Push($entry.FullName)
            }
        }
        if ($emptyTree) {
            for ($index = $directories.Count - 1; $index -ge 0; $index--) {
                # Nonrecursive removal also fails safely if a file appeared.
                [IO.Directory]::Delete($directories[$index], $false)
            }
        }
    }
}
Remove-EmptyPhaseScratch
$testRoot = Join-Path $scratchRoot ('continuation40/repository-gate-' + [Guid]::NewGuid().ToString('N'))
if (-not $testRoot.StartsWith($projectRoot + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) { throw 'Scratch escaped ProjectX' }
if (Test-Path -LiteralPath $testRoot) { throw 'Repository gate requires a fresh exclusive task directory' }
$generatedPreexisting = @()
foreach ($generated in @((Join-Path $coreRoot 'build'), (Join-Path $coreRoot 'src/xaip_core.egg-info'))) {
    if (Test-Path -LiteralPath $generated) { $generatedPreexisting += [IO.Path]::GetFullPath($generated) }
}
$savedEnvironment=@{}
foreach ($name in @('TEMP','TMP','PYTHONPATH','PYTHONDONTWRITEBYTECODE','PYTHONHASHSEED','PYTEST_DISABLE_PLUGIN_AUTOLOAD','PROJECTX_POST_CLEANUP_CHECK','PROJECTX_TEST_RETIREMENT')) {
    $savedEnvironment[$name]=[Environment]::GetEnvironmentVariable($name,'Process')
}
try {
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONHASHSEED='0'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:PYTHONPATH=Join-Path $coreRoot 'src'
$env:TEMP=$testRoot
$env:TMP=$testRoot
$env:PROJECTX_POST_CLEANUP_CHECK='0'
$env:PROJECTX_TEST_RETIREMENT='1'
New-Item -ItemType Directory -Path $testRoot -Force | Out-Null
$pytestRoot=Join-Path $testRoot 'pytest'
$pytestExit=1
Push-Location $coreRoot
try {
    & $developmentPython -B -m pytest -q --tb=short -p no:cacheprovider -W error --basetemp="$pytestRoot" -o tmp_path_retention_policy=failed -o tmp_path_retention_count=0
    $pytestExit=$LASTEXITCODE
} finally {
    Pop-Location
    $env:PROJECTX_TEST_RETIREMENT='0'
    # This approved parent-run entrypoint archives/validates public fixture and
    # fresh allowlisted packaging bytes, preserves failed pending recovery, and
    # consolidates into current Revision 10 validation documentation when present
    # (legacy runs use their existing Revision 8/3 archive) before
    # retiring its per-run tar. Unknown/preexisting sibling trees stay untouched.
    $finishArguments = @('-B', (Join-Path $coreRoot 'tests/conftest.py'), '--finish-gate', '--run-root', $testRoot,
        '--outcome', $(if ($pytestExit -eq 0) { 'passed' } else { 'failed' }))
    foreach ($generated in $generatedPreexisting) { $finishArguments += @('--preexisting', $generated) }
    & $developmentPython @finishArguments
    $cleanupExit=$LASTEXITCODE
    if ($cleanupExit -ne 0) { Write-Output 'Repository gate evidence or pending recovery remains for parent review' }
    Remove-EmptyPhaseScratch
}
# No post-cleanup command needs temporary files. Avoid inheriting a caller's
# now-removed phase directory; Python's default system temp is used if needed.
$env:TEMP=$null
$env:TMP=$null
Remove-EmptyPhaseScratch
& $developmentPython -B (Join-Path $PSScriptRoot 'repo_hygiene.py')
$hygieneExit=$LASTEXITCODE
if ($pytestExit -ne 0) { exit $pytestExit }
if ($cleanupExit -ne 0) { exit $cleanupExit }
if ($hygieneExit -ne 0) { exit $hygieneExit }
# Run the very same actual-state pytest assertion without starting a new pytest
# session, which would recreate required TEMP/TMP/basetemp scratch.
$env:PROJECTX_POST_CLEANUP_CHECK='1'
& $developmentPython -B -c "import runpy,sys; runpy.run_path(sys.argv[1])['test_monorepo_hygiene_limits']()" (Join-Path $coreRoot 'tests/test_monorepo_hygiene.py')
$assertionExit=$LASTEXITCODE
$env:PROJECTX_POST_CLEANUP_CHECK='0'
exit $assertionExit
} finally {
    foreach ($name in $savedEnvironment.Keys) {
        if ($null -eq $savedEnvironment[$name]) {
            Remove-Item -LiteralPath ('Env:'+$name) -ErrorAction SilentlyContinue
        } else {
            [Environment]::SetEnvironmentVariable($name,$savedEnvironment[$name],'Process')
        }
    }
}
